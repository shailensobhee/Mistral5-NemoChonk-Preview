#!/bin/bash
# usage: bench.sh <port> <tag> [served-name] [hf-repo-dir-name] [concurrencies]
P=$1; TAG=$2; NAME=${3:-nano}; REPO=${4:-models--mistralai--NemoChonk-Nano-95B-A7B-Preview}
CS=${5:-"1 4 16 64"}
OUT=/work/bench; mkdir -p $OUT
M=$(ls -d /work/hf/hub/$REPO/snapshots/*/)
for C in $CS; do
  N=$(( C*8 )); [ $N -lt 16 ] && N=16
  vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --base-url http://127.0.0.1:$P --model $NAME --tokenizer $M --tokenizer-mode mistral \
    --dataset-name random --random-input-len 2048 --random-output-len 512 --ignore-eos \
    --num-prompts $N --max-concurrency $C --percentile-metrics ttft,tpot,itl,e2el \
    --save-result --result-dir $OUT --result-filename ${TAG}_c${C}.json > $OUT/${TAG}_c${C}.log 2>&1
  echo "$TAG c=$C rc=$?"; grep -E "Output token throughput|Mean TTFT|Mean TPOT|Failed" $OUT/${TAG}_c${C}.log
done
