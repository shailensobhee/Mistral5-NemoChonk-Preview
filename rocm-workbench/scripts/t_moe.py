"""Standalone numerical test: ML5 native a8w4 MoE vs dequantized torch reference.
Uses real Nano expert weights from layer 3 (packed MXFP4) if found, else random."""
import os, sys, time, glob, json, torch
sys.path.insert(0, "/work/fork")
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
torch.manual_seed(0)
dev = "cuda"

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel
import vllm.distributed.parallel_state as ps

cfg = VllmConfig()
with set_current_vllm_config(cfg):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", os.environ.get("MP","29533"))
    init_distributed_environment(1, 0, "env://", 0, "nccl")
    initialize_model_parallel(1, 1)

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        _swizzle_mxfp4, dequantize_mxfp4_e8m0, get_aiter_mx_scale_swizzle, weight_mx_scale)
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import mx_scale_kwargs
    from vllm.models.mistral.mistral_large5.nvidia.aiter_mxfp4_mxfp8_relu2_moe import (
        ml5_a8w4_moe_forward, clamped_relu2_bf16)

    E, K, N = 512, 768, 4096   # experts, latent (hidden into experts), expert hidden
    TOPK, CLAMP = 10, 16.0

    # --- weights: try real checkpoint tensors
    src = "random"
    w1q = w1s = w2q = w2s = None
    try:
        from safetensors import safe_open
        snap = glob.glob("/work/hf/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/*/")[0]
        idx = None
        for f in sorted(glob.glob(snap + "*.safetensors")):
            with safe_open(f, "pt") as sf:
                ks = [k for k in sf.keys() if ".3." in k and "expert" in k]
                if ks and idx is None:
                    idx = (f, ks)
        if idx:
            print("ckpt keys sample:", idx[1][:8])
    except Exception as e:
        print("ckpt probe failed:", e)

    def rand_mx(E, N, K):
        q = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
        s = torch.randint(118, 124, (E, N, K // 32), dtype=torch.uint8, device=dev)
        return q, s
    w1q, w1s = rand_mx(E, N, K)
    w2q, w2s = rand_mx(E, K, N)

    w1_ref = dequantize_mxfp4_e8m0(w1q, w1s, torch.float32)   # E,N,K
    w2_ref = dequantize_mxfp4_e8m0(w2q, w2s, torch.float32)   # E,K,N

    w1t, _, w1sc = _swizzle_mxfp4(w1q, w1s)
    w2t, _, w2sc = _swizzle_mxfp4(w2q, w2s)
    swz = get_aiter_mx_scale_swizzle()
    print("swizzle:", swz, "w1 data", tuple(w1t.storage.data.shape), w1t.storage.data.stride())

    def ref(x, tw, ti):
        out = torch.zeros(x.shape[0], K, device=dev)
        for t in range(x.shape[0]):
            for j in range(TOPK):
                e = ti[t, j].item()
                h = (x[t].float() @ w1_ref[e].T).to(torch.bfloat16)
                h = clamped_relu2_bf16(h, CLAMP).float()
                out[t] += tw[t, j] * (h @ w2_ref[e].T)
        return out

    for M in (1, 4, 37, 256):
        x = (torch.randn(M, K, device=dev) * 0.5).to(torch.bfloat16)
        logits = torch.randn(M, E, device=dev)
        ti = torch.topk(logits, TOPK, -1).indices.to(torch.int32)
        tw = torch.softmax(torch.randn(M, TOPK, device=dev), -1)
        y = ml5_a8w4_moe_forward(x, w1t.storage.data, w1sc.storage.data, w2t.storage.data,
                                 w2sc.storage.data, tw, ti, CLAMP, swizzle_mx_scale=swz)
        torch.cuda.synchronize()
        Mr = min(M, 8)
        r = ref(x[:Mr], tw[:Mr], ti[:Mr])
        yy = y[:Mr, :K].float()
        cos = torch.nn.functional.cosine_similarity(yy.flatten(), r.flatten(), 0).item()
        rel = ((yy - r).norm() / r.norm()).item()
        print(f"M={M:4d} out={tuple(y.shape)} cos={cos:.5f} relerr={rel:.4f}")
        t0 = time.time()
        for _ in range(20):
            ml5_a8w4_moe_forward(x, w1t.storage.data, w1sc.storage.data, w2t.storage.data,
                                 w2sc.storage.data, tw, ti, CLAMP, swizzle_mx_scale=swz)
        torch.cuda.synchronize(); print(f"   native {1e3*(time.time()-t0)/20:.3f} ms/iter")
print("DONE")
