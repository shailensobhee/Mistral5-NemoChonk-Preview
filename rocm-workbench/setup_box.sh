#!/bin/bash
# Recreate the NemoChonk-on-MI350X (gfx950) workspace on a fresh box.
# Usage (on the box, NOT in a container):  W=/path/with/space bash setup_box.sh [nano|flash|both]
# Layout (same as the original box, mounted at /work inside the container):
#   $W/fork        Mistral5-NemoChonk-Preview, branch rocm-mi300x-mi350x (editable vLLM build)
#   $W/aiter-src   ROCm/aiter fork, branch relu2-tanh-clamp-a8w4-epilogue (fused epilogue hook)
#   $HF            HF cache, default $W/hf; set HF=<dir on a bigger disk> for Flash (241G).
#                  Mounted at /work/hf. Weights are re-downloaded, never modified by this work.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)   # resolve before any cd
W=${W:?set W to the work dir}
MODELS=${1:-nano}
HF=${HF:-$W/hf}
# image digest the published results were produced with (nightly tag moves)
IMG=${IMG:-vllm/vllm-openai-rocm@sha256:3fcd5af3b9c4bb369fbdb0f5d6873666059a9eb475d1c3955cf455110608fbf8}
C=${C:-nemo-$USER}
mkdir -p $W/logs $W/bench $HF
cd $W
[ -d fork ] || git clone -b rocm-mi300x-mi350x https://github.com/shailensobhee/Mistral5-NemoChonk-Preview fork
[ -d aiter-src ] || git clone --filter=blob:none -b relu2-tanh-clamp-a8w4-epilogue https://github.com/shailensobhee/aiter aiter-src
cp -n $HERE/scripts/*.sh $HERE/scripts/*.py $W/

# weights: host-side hf CLI in a venv (unmodified upstream checkpoints, so a re-download is exact)
[ -x $W/venv/bin/hf ] || { python3 -m venv $W/venv && $W/venv/bin/pip -q install -U "huggingface_hub[hf_xet]"; }
dl() { HF_HOME=$HF $W/venv/bin/hf download mistralai/$1 --max-workers 16 > $W/logs/dl-$2.log 2>&1; }
case $MODELS in
  nano)  dl NemoChonk-Nano-95B-A7B-Preview nano & ;;
  flash) dl NemoChonk-Flash-422B-A24B-Preview flash & ;;
  both)  { dl NemoChonk-Nano-95B-A7B-Preview nano; dl NemoChonk-Flash-422B-A24B-Preview flash; } & ;;
esac
DLPID=$!

docker pull $IMG
docker rm -f $C 2>/dev/null || true
docker run -d --name $C --network host --ipc host --shm-size 64g \
  --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined --cap-add SYS_PTRACE \
  -v $W:/work -v $HF:/work/hf -e HF_HOME=/work/hf --entrypoint sleep $IMG infinity

# AITER overlay: the container's aiter + the 3 changed files and the test from the fork branch.
docker exec $C bash -lc '
set -e
SP=$(python3 -c "import sysconfig;print(sysconfig.get_paths()[\"purelib\"])")
rm -rf /work/aiter-dev; mkdir -p /work/aiter-dev
cp -r $SP/aiter $SP/aiter_meta /work/aiter-dev/ 2>/dev/null || cp -r $SP/aiter /work/aiter-dev/
cd /work/aiter-src
for f in aiter/ops/triton/_triton_kernels/moe/activations.py aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a8w4.py aiter/ops/triton/moe/moe_op_gemm_a8w4.py; do cp $f /work/aiter-dev/$f; done
mkdir -p /work/aiter-dev/op_tests && cp -r op_tests/triton_tests /work/aiter-dev/op_tests/
PYTHONPATH=/work/aiter-dev python3 -c "import inspect; from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_gemm_a8w4 as f; assert \"relu2_tanh_clamp_limit\" in inspect.signature(f).parameters; print(\"AITER_HOOK_OK\")"
'

docker exec $C pip install -q tblib >/dev/null 2>&1 || true   # vLLM tests/conftest.py needs it

# gfx950 editable build of the fork (logs to $W/logs/build.log)
docker exec $C bash -lc 'bash /work/build.sh' > $W/logs/build.log 2>&1
grep -E "BUILD_OK|BUILD_EXIT" $W/logs/build.log

wait $DLPID; tail -c 300 $W/logs/dl-*.log
echo SETUP_DONE
echo "serve: docker exec -d $C bash -lc 'GPU=0 PORT=8011 PYTHONPATH=/work/aiter-dev bash /work/serve.sh > /work/logs/serve.log 2>&1'"
