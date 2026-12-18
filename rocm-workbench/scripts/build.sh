#!/bin/bash
# runs INSIDE nemo-shailens: build Mistral NemoChonk fork (patched) for gfx950
set -x
cd /work/fork; git config --global --add safe.directory /work/fork
SP=$(python3 -c "import sysconfig;print(sysconfig.get_paths()['purelib'])")
pip freeze 2>/dev/null | grep -i -E "^(torch|torchvision|torchaudio|triton|amd-aiter)==" > /work/constraints.txt
cat /work/constraints.txt

[ -d $SP/vllm ] && mv $SP/vllm /work/vllm-residual-$(date +%s)

PYTORCH_ROCM_ARCH=gfx950 MAX_JOBS=128 VLLM_TARGET_DEVICE=rocm SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0+nemochonk pip install --no-deps --no-build-isolation -e . 2>&1 | tail -30
cd /work && python3 -c "import vllm,vllm._C_stable_libtorch,vllm._moe_C_stable_libtorch,vllm._rocm_C,torch;print('BUILD_OK',vllm.__version__,vllm.__file__,torch.__version__)"
echo BUILD_EXIT $?
