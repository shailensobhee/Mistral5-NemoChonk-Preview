"""Kernel A/B: vendored RELU2_CLAMP (sigmoid tanh) vs AITER hook (libdevice tanh)."""
import os, sys, torch
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
sys.path.insert(0, "/work/fork")  # vendored copy lives at HEAD of /work/fork
sys.path.insert(0, "/work/aiter-dev")
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.utils.network_utils import get_open_port

with set_current_vllm_config(VllmConfig()):
    init_distributed_environment(1, 0, f"tcp://127.0.0.1:{get_open_port()}", 0, "nccl")
    initialize_model_parallel(1, 1)
    import aiter
    print("aiter:", aiter.__file__)
    from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4 as hook
    from vllm.models.mistral.mistral_large5.nvidia._aiter_a8w4_ml5 import moe_gemm_a8w4_ml5 as vend
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        _swizzle_mxfp4, get_aiter_mx_scale_swizzle)
    from vllm.models.mistral.mistral_large5.nvidia.aiter_mxfp4_mxfp8_relu2_moe import _sort_routing, _identity_expert_map
    from aiter.ops.triton.quant import dynamic_mxfp8_quant
    torch.manual_seed(0)
    dev = "cuda"; E, K, N, TOPK, C = 512, 768, 4096, 10, 16.0
    w1q = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    w1s = torch.randint(118, 124, (E, N, K // 32), dtype=torch.uint8, device=dev)
    w1t, _, w1sc = _swizzle_mxfp4(w1q, w1s)
    swz = get_aiter_mx_scale_swizzle()
    for M in (1, 16, 64, 256, 1024):
        x = (torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16)
        ids = torch.topk(torch.randn(M, E, device=dev), TOPK, -1).indices.to(torch.int32)
        tw = torch.softmax(torch.randn(M, TOPK, device=dev), -1)
        rd, gi, si, gv = _sort_routing(tw, ids, _identity_expert_map(E, dev), E)
        xq, xs = dynamic_mxfp8_quant(x, quant_dtype=torch.float8_e4m3fn)
        src = (gi.to(torch.long) // TOPK).clamp_(0, M - 1)
        xq, xs = xq[src], xs[src]
        common = dict(gather_indx=None, swizzle_mx_scale=swz, apply_swiglu=False, out_mx_quant=True)
        def run_h():
            return hook(xq, w1t.storage.data, xs, w1sc.storage.data, None, None, None, rd, relu2_tanh_clamp_limit=C, **common)
        def run_v():
            return vend(xq, w1t.storage.data, xs, w1sc.storage.data, None, None, None, rd, relu2_clamp=C, **common)
        oh, ov = run_h(), run_v()
        same = [torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(oh, ov)]
        res = {}
        for name, fn in (("vend", run_v), ("hook", run_h), ("vend2", run_v), ("hook2", run_h)):
            for _ in range(5): fn()
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(100): fn()
            e.record(); torch.cuda.synchronize()
            res[name] = s.elapsed_time(e) / 100 * 1000
        print(f"M={M:5d} bitexact(q,scale)={same} " + " ".join(f"{k}={v:.1f}us" for k, v in res.items()))
