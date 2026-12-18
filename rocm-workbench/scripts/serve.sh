#!/bin/bash
# runs INSIDE nemo-shailens: serve NemoChonk-Nano with Mistral's recommended config on 1 GPU
cd /work
export HIP_VISIBLE_DEVICES=${GPU:-0} VLLM_ROCM_USE_AITER=1 HF_HOME=/work/hf
exec vllm serve $(ls -d /work/hf/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/*/) --served-model-name nano --port ${PORT:-8011} \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --speculative-config.method mtp --speculative-config.num_speculative_tokens 3 \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len ${MAXLEN:-1048576} "$@"
