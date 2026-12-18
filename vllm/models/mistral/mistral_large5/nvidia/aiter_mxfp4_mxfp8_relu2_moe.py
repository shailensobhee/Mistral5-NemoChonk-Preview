# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native MXFP4 x MXFP8 routed experts for Mistral 5 (ML5) on ROCm gfx950.

ML5 routed experts are non-gated (w1 -> act -> w2) with a tanh-clamped squared
ReLU. No AITER fused MoE kernel implements that activation, so without this
class the MXFP4 oracle falls back to OCP-MX emulation (dequantize-on-the-fly).

This runs both expert GEMMs on AITER's native gfx950 `moe_gemm_a8w4` kernel
(MXFP4 weights, MXFP8 e4m3 activations with E8M0 1x32 scales). That is the same
numeric scheme the CUDA path serves (`mistral_*_mxfp4_mxfp8_routed_experts`).

When the installed AITER exposes `moe_gemm_a8w4(relu2_tanh_clamp_limit=...)`,
the activation and the MXFP8 requant run in GEMM1's epilogue (one kernel, the
bf16 intermediate never reaches HBM). Older AITER builds run the activation and
a dynamic MXFP8 requant between the two GEMMs instead.

Set VLLM_ROCM_USE_AITER_ML5_MXFP4=0 to fall back to OCP-MX emulation.
"""

import functools
import inspect

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.triton_utils import triton

__all__ = ["AiterMxfp4Mxfp8ClampedReLU2Experts", "ml5_a8w4_moe_forward"]


def native_enabled() -> bool:
    return envs.VLLM_ROCM_USE_AITER_ML5_MXFP4


@functools.cache
def aiter_has_fused_relu2() -> bool:
    """Whether AITER's a8w4 MoE GEMM has the clamped-ReLU^2 epilogue."""
    try:
        from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
    except ImportError:
        return False
    return "relu2_tanh_clamp_limit" in inspect.signature(moe_gemm_a8w4).parameters


def _raw(t):
    if t is None or isinstance(t, torch.Tensor):
        return t
    return t.storage.data if hasattr(t, "storage") else t


_IDENTITY_MAPS: dict[tuple[int, torch.device], torch.Tensor] = {}


def _identity_expert_map(n: int, device: torch.device) -> torch.Tensor:
    key = (n, device)
    m = _IDENTITY_MAPS.get(key)
    if m is None:
        m = torch.arange(n, dtype=torch.int32, device=device)
        _IDENTITY_MAPS[key] = m
    return m


def _sort_routing(topk_weights, topk_ids, expert_map, num_local_experts):
    """Expert-sort pre-chosen top-k into AITER RoutingData (modular path)."""
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData,
        RoutingData,
        _compute_expt_data_internal,
        ep_sort_routing,
    )

    n_tokens, topk = topk_ids.shape
    n_gates = n_tokens * topk
    block_m = max(
        16, min(triton.next_power_of_2(max(1, n_gates // num_local_experts)), 128)
    )
    bufs = _compute_expt_data_internal(
        num_local_experts, n_gates, block_m, topk_ids.device
    )
    hist, gather_idx, scatter_idx, gate_scal, gate_valid, _ = ep_sort_routing(
        topk_weights,
        topk_ids,
        expert_map,
        num_local_experts,
        None,
        n_tokens,
        topk,
        n_gates,
        bufs,
    )
    hist = hist[:num_local_experts]
    routing_data = RoutingData(
        block_m,
        gate_scal,
        hist,
        num_local_experts,
        topk,
        ExptData(hist, *bufs[:3]),
    )
    return routing_data, gather_idx, scatter_idx, gate_valid


def clamped_relu2_bf16(x: torch.Tensor, clamp: float) -> torch.Tensor:
    # Same rounding points as ML5's reference `clamped_relu2`.
    c = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)
    return torch.relu(c).square()


def ml5_a8w4_moe_forward(
    hidden_states: torch.Tensor,
    w1_data: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_data: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    clamp: float,
    expert_map: torch.Tensor | None = None,
    swizzle_mx_scale: str | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    fuse_act: bool | None = None,
) -> torch.Tensor:
    """Hidden (M,K) bf16 -> (M,H) bf16. Weights: [E,K/2,N] column-major MXFP4.

    fuse_act: None = fuse the activation into GEMM1 when AITER supports it.
    """
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4
    from aiter.ops.triton.quant import dynamic_mxfp8_quant

    num_local_experts = w1_data.shape[0]
    if expert_map is None:
        expert_map = _identity_expert_map(num_local_experts, topk_ids.device)
    routing_data, gather_idx, scatter_idx, gate_valid = _sort_routing(
        topk_weights.to(torch.float32),
        topk_ids.to(torch.int32),
        expert_map.to(torch.int32),
        num_local_experts,
    )
    x_q, x_s = dynamic_mxfp8_quant(
        hidden_states.to(torch.bfloat16).contiguous(), quant_dtype=torch.float8_e4m3fn
    )
    # ep_sort leaves gather slots past the live gates unwritten: gather rows
    # ourselves (MXFP8 is per-row, so gather-after-quant is exact).
    src = (gather_idx.to(torch.long) // topk_ids.shape[1]).clamp_(0, x_q.shape[0] - 1)
    x_q, x_s = x_q[src], x_s[src]

    if fuse_act is None:
        fuse_act = aiter_has_fused_relu2()
    if fuse_act:
        # One kernel: GEMM1 -> clamped ReLU^2 -> MXFP8 (e4m3 + e8m0 1x32) in
        # the epilogue; the bf16 intermediate never touches HBM.
        h_q, h_s = moe_gemm_a8w4(
            x_q,
            w1_data,
            x_s,
            w1_scale,
            None,
            None,
            w1_bias,
            routing_data,
            gather_indx=None,
            swizzle_mx_scale=swizzle_mx_scale,
            apply_swiglu=False,
            out_mx_quant=True,
            relu2_tanh_clamp_limit=float(clamp),
        )
    else:
        h = moe_gemm_a8w4(
            x_q,
            w1_data,
            x_s,
            w1_scale,
            None,
            None,
            w1_bias,
            routing_data,
            gather_indx=None,
            swizzle_mx_scale=swizzle_mx_scale,
            out_dtype=torch.bfloat16,
            apply_swiglu=False,
        )
        h = clamped_relu2_bf16(h, clamp)
        h_q, h_s = dynamic_mxfp8_quant(h, quant_dtype=torch.float8_e4m3fn)
    return moe_gemm_a8w4(
        h_q,
        w2_data,
        h_s,
        w2_scale,
        None,
        None,
        w2_bias,
        routing_data,
        scatter_indx=scatter_idx,
        gammas=routing_data.gate_scal,
        swizzle_mx_scale=swizzle_mx_scale,
        out_dtype=torch.bfloat16,
        gate_valid=gate_valid,
    )


class AiterMxfp4Mxfp8ClampedReLU2Experts(mk.FusedMoEExpertsModular):
    """ML5 routed experts: AITER gfx950 MXFP4 x MXFP8 GEMMs + clamped ReLU^2."""

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
            prepare_triton_mxfp4_weights,
        )

        # Non-gated: w1 has N = intermediate rows, no gate/up interleave.
        return prepare_triton_mxfp4_weights(
            layer,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
            interleave_gate_up=False,
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_current_device() -> bool:
        if not native_enabled() or not rocm_aiter_ops.is_enabled():
            return False
        from vllm.platforms.rocm import on_gfx950

        return on_gfx950()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key in (None, kMxfp8Dynamic)

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.CLAMPED_RELU2_NO_MUL

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return not moe_parallel_config.enable_eplb and moe_parallel_config.dp_size <= 1

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
            TopKWeightAndReduceNoOP,
        )

        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (0,), (0,), (M, self.moe_config.hidden_dim)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
            get_aiter_mx_scale_swizzle,
            weight_mx_scale,
        )

        assert activation == MoEActivation.CLAMPED_RELU2_NO_MUL, activation
        assert not apply_router_weight_on_input
        clamp = self.moe_config.activation_clamped_relu2_limit
        assert clamp is not None
        qc = self.quant_config
        out = ml5_a8w4_moe_forward(
            hidden_states,
            _raw(w1),
            weight_mx_scale(qc.w1_precision).storage.data,
            _raw(w2),
            weight_mx_scale(qc.w2_precision).storage.data,
            topk_weights,
            topk_ids,
            clamp,
            expert_map=expert_map,
            swizzle_mx_scale=get_aiter_mx_scale_swizzle(),
            w1_bias=qc.w1_bias,
            w2_bias=qc.w2_bias,
        )
        output.copy_(out[: output.shape[0], : output.shape[1]])
