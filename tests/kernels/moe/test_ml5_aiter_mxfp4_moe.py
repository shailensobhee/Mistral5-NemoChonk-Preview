# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 (ML5) MXFP4 routed experts on ROCm gfx950.

- Backend selection (GPU-free, mocked platform): the clamped-ReLU^2 activation
  picks AiterMxfp4Mxfp8ClampedReLU2Experts on gfx950 and OCP-MX emulation when
  the device is not gfx950 or VLLM_ROCM_USE_AITER_ML5_MXFP4=0. Other
  activations never pick it.
- Numerics (gfx950 only): the native AITER MXFP4 x MXFP8 forward, with the
  activation both fused into GEMM1 and run separately, against a dequantized
  float32 reference.
"""

from unittest.mock import patch

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.import_utils import has_triton_kernels

if not current_platform.is_rocm():
    pytest.skip("This test can only run on ROCm.", allow_module_level=True)

from tests.kernels.moe.utils import make_dummy_moe_config  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (  # noqa: E402
    OCP_MXQuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (  # noqa: E402
    Mxfp4MoeBackend,
    select_deepseek_v4_mxfp4_moe_backend,
)
from vllm.models.mistral.mistral_large5.nvidia.aiter_mxfp4_mxfp8_relu2_moe import (  # noqa: E402
    AiterMxfp4Mxfp8ClampedReLU2Experts,
)

from vllm._aiter_ops import rocm_aiter_ops  # noqa: E402  # isort: skip

_CLAMP = 16.0


def _ml5_config(activation=MoEActivation.CLAMPED_RELU2_NO_MUL):
    cfg = make_dummy_moe_config(
        num_experts=64,
        experts_per_token=4,
        hidden_dim=768,
        intermediate_size=1024,
        activation=activation,
    )
    cfg.activation_clamped_relu2_limit = _CLAMP
    return cfg


def _device(gfx950: bool, aiter: bool = True):
    return (
        patch("vllm.platforms.rocm.on_gfx950", return_value=gfx950),
        patch.object(rocm_aiter_ops, "is_enabled", return_value=aiter),
    )


@pytest.mark.parametrize(
    "gfx950,aiter,env,expected",
    [
        (True, True, "1", AiterMxfp4Mxfp8ClampedReLU2Experts),
        (True, True, "0", OCP_MXQuantizationEmulationTritonExperts),
        (True, False, "1", OCP_MXQuantizationEmulationTritonExperts),
        (False, True, "1", OCP_MXQuantizationEmulationTritonExperts),
    ],
)
def test_ml5_backend_selection(monkeypatch, gfx950, aiter, env, expected):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_ML5_MXFP4", env)
    p_dev, p_aiter = _device(gfx950, aiter)
    # AITER's own MXFP4 MoE kernels (swiglu only) must not be what blocks or
    # admits the ML5 path; disable them so selection falls to the ML5 class or
    # emulation.
    with (
        p_dev,
        p_aiter,
        patch.object(rocm_aiter_ops, "is_fused_moe_enabled", return_value=False),
    ):
        backend, cls = select_deepseek_v4_mxfp4_moe_backend(_ml5_config())
    assert cls is expected
    if expected is AiterMxfp4Mxfp8ClampedReLU2Experts:
        assert backend is Mxfp4MoeBackend.AITER_ML5_MXFP4_MXFP8
    else:
        assert backend is Mxfp4MoeBackend.EMULATION


@pytest.mark.parametrize("activation", [MoEActivation.SILU, MoEActivation.SWIGLUOAI])
def test_ml5_experts_reject_other_activations(activation):
    assert not AiterMxfp4Mxfp8ClampedReLU2Experts._supports_activation(activation)
    assert AiterMxfp4Mxfp8ClampedReLU2Experts._supports_activation(
        MoEActivation.CLAMPED_RELU2_NO_MUL
    )


# ---------------------------------------------------------------- numerics ---


def _on_gfx950() -> bool:
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


@pytest.fixture(scope="module")
def _dist():
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
    from vllm.utils.network_utils import get_open_port

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            1, 0, f"tcp://127.0.0.1:{get_open_port()}", 0, "nccl"
        )
        initialize_model_parallel(1, 1)
        yield
    cleanup_dist_env_and_memory()


@pytest.mark.skipif(not _on_gfx950(), reason="native MXFP4 MoE requires gfx950")
@pytest.mark.skipif(not has_triton_kernels(), reason="triton_kernels not available")
@pytest.mark.parametrize("m", [1, 7, 64, 256])
@pytest.mark.parametrize("fuse_act", [False, True])
def test_ml5_native_forward_matches_reference(_dist, m, fuse_act):
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        _swizzle_mxfp4,
        dequantize_mxfp4_e8m0,
        get_aiter_mx_scale_swizzle,
    )
    from vllm.models.mistral.mistral_large5.nvidia.aiter_mxfp4_mxfp8_relu2_moe import (  # noqa: E501
        aiter_has_fused_relu2,
        clamped_relu2_bf16,
        ml5_a8w4_moe_forward,
    )

    if fuse_act and not aiter_has_fused_relu2():
        pytest.skip("installed AITER lacks moe_gemm_a8w4(relu2_tanh_clamp_limit=)")

    torch.manual_seed(0)
    dev = "cuda"
    e, k, n, topk = 64, 768, 1024, 4

    def rand_mx(rows, cols):
        q = torch.randint(0, 256, (e, rows, cols // 2), dtype=torch.uint8, device=dev)
        s = torch.randint(
            118, 124, (e, rows, cols // 32), dtype=torch.uint8, device=dev
        )
        return q, s

    w1q, w1s = rand_mx(n, k)
    w2q, w2s = rand_mx(k, n)
    w1_ref = dequantize_mxfp4_e8m0(w1q, w1s, torch.float32)  # [E, N, K]
    w2_ref = dequantize_mxfp4_e8m0(w2q, w2s, torch.float32)  # [E, K, N]
    w1t, _, w1sc = _swizzle_mxfp4(w1q, w1s)
    w2t, _, w2sc = _swizzle_mxfp4(w2q, w2s)

    x = (torch.randn(m, k, device=dev) * 0.5).to(torch.bfloat16)
    topk_ids = torch.topk(torch.randn(m, e, device=dev), topk, -1).indices
    topk_ids = topk_ids.to(torch.int32)
    topk_w = torch.softmax(torch.randn(m, topk, device=dev), -1)

    out = ml5_a8w4_moe_forward(
        x,
        w1t.storage.data,
        w1sc.storage.data,
        w2t.storage.data,
        w2sc.storage.data,
        topk_w,
        topk_ids,
        _CLAMP,
        swizzle_mx_scale=get_aiter_mx_scale_swizzle(),
        fuse_act=fuse_act,
    )[:m, :k].float()

    ref = torch.zeros(m, k, device=dev)
    for t in range(m):
        for j in range(topk):
            ex = int(topk_ids[t, j])
            h = (x[t].float() @ w1_ref[ex].T).to(torch.bfloat16)
            h = clamped_relu2_bf16(h, _CLAMP).float()
            ref[t] += topk_w[t, j] * (h @ w2_ref[ex].T)

    # MXFP8 activations (e4m3, 1x32 E8M0) on both GEMM inputs bound the error.
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), 0)
    rel = (out - ref).norm() / ref.norm()
    assert cos > 0.995, f"cos={cos:.5f}"
    assert rel < 0.08, f"relerr={rel:.4f}"
