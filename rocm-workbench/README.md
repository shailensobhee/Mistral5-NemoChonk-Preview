# rocm-workbench: NemoChonk on MI350X (gfx950)

Scaffolding to reproduce the ROCm bring-up of NemoChonk Nano / Flash on a fresh MI350X box.
Lives on branch `rocm-mi350x-workbench` (on top of `rocm-mi300x-mi350x`) so the PR branch stays clean.

## Pieces

- Model code: this repo, branch `rocm-mi300x-mi350x` (editable vLLM build for gfx950).
- Fused activation epilogue: https://github.com/shailensobhee/aiter branch `relu2-tanh-clamp-a8w4-epilogue`
  (`moe_gemm_a8w4(..., relu2_tanh_clamp_limit=L)`). vLLM feature-detects it; without it the ML5 experts
  fall back to the unfused native AITER MXFP4 path.
- Container: `vllm/vllm-openai-rocm` nightly-rocm101, pinned by digest in `setup_box.sh`
  (torch 2.14 / ROCm 10.1 / Python 3.14, see `results/container-constraints.txt`).
- Weights: unmodified upstream `mistralai/NemoChonk-*-Preview` checkpoints, re-downloaded.

## Fresh box

```
git clone -b rocm-mi350x-workbench https://github.com/shailensobhee/Mistral5-NemoChonk-Preview wb
W=/data/$USER/nemo bash wb/rocm-workbench/setup_box.sh nano     # or flash | both
HF=$HOME/nemo-hf W=... bash wb/rocm-workbench/setup_box.sh both  # weights on another disk (Flash = 241G)
```

Then, inside the container (`/work` = `$W`):

- Nano, 1 GPU: `GPU=0 PORT=8011 PYTHONPATH=/work/aiter-dev bash /work/serve.sh`
- Flash, TP=4: `GPUS=4,5,6,7 PORT=8013 PYTHONPATH=/work/aiter-dev bash /work/serve_flash.sh`
- Functional checks: `python3 /work/t_gen.py` (8011), `t_gen_flash.py` (8013), `t_gen_hook.py` (8014)
- Benchmark: `bash /work/bench.sh <port> <tag> [nano|flash] [hf-repo-dir] ["1 4 16 64"]`

Drop `PYTHONPATH=/work/aiter-dev` to run on stock AITER (unfused fallback).
Check `amd-smi process` first: these boxes are shared.

## Tests

```
cd /work/fork && PYTHONPATH=/work/aiter-dev pytest -q tests/kernels/moe/test_ml5_aiter_mxfp4_moe.py   # 14 passed
cd /work/aiter-dev && PYTHONPATH=/work/aiter-dev pytest -q op_tests/triton_tests/moe/test_moe_gemm_a8w4.py -k "triton and 4.0"   # 424 passed
```

## Historical scripts

`scripts/t_moe.py` (layer-level numerics/timing) and `scripts/ab_kernel.py` (bit-exactness A/B of the
AITER hook vs the old vendored kernel) were written against intermediate commits; `ab_kernel.py` imports the
vendored `_aiter_a8w4_ml5*.py` removed in 8a89ca7, so it needs `679ff4f`. Neither was re-run on the current head.

## results/bench

Raw `vllm bench serve` output (random 2048 in / 512 out, concurrency 1/4/16/64), Nano unless named `flash*`:
`emu` = emulated MXFP4 baseline, `native` / `fused` = native AITER path unfused / vendored fused kernel,
`aiterhook`, `ab-*`, `ab2-*` = AITER-hook vs vendored A/B runs.
