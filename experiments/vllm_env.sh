# shellcheck shell=bash
# Environment for every vLLM start in this project, sourced on the GPU machines
# by start_vllm.sh and coldstart_breakdown.sh, so that cold-start and serving
# runs use the same settings.
#
# Why it exists: the earlier serving runs (results/routing_gpu, autoscale_gpu,
# engine_trace) started vLLM without the virtualenv's bin/ directory on PATH.
# FlashInfer then found no ninja, and vLLM disabled its FlashInfer kernels
# ("FlashInfer kernels are disabled" in those logs), while the cold-start runs,
# which did have it on PATH, used them.
#
#   . ~/vllm_env.sh
#   vllm_env_check || exit 1   # prints one line; fails if FlashInfer cannot build
#   vllm_env_versions          # one line of package, driver and GPU versions

VENV=${VENV:-$HOME/vllm-env}
case ":$PATH:" in *":$VENV/bin:"*) ;; *) PATH="$VENV/bin:$PATH" ;; esac
if [ -z "${CUDA_HOME:-}" ]; then
  for _d in /usr/local/cuda /opt/nvidia/cuda; do
    if [ -x "$_d/bin/nvcc" ]; then CUDA_HOME=$_d; break; fi
  done
  unset _d
fi
if [ -n "${CUDA_HOME:-}" ]; then
  case ":$PATH:" in *":$CUDA_HOME/bin:"*) ;; *) PATH="$PATH:$CUDA_HOME/bin" ;; esac
  export CUDA_HOME
fi
export PATH VENV

# One line saying what FlashInfer needs to build its kernels; returns 1 if
# ninja or nvcc is missing (vLLM would then disable FlashInfer without failing).
vllm_env_check() {
  local ninja nvcc
  ninja=$(command -v ninja || true)
  nvcc=$(command -v nvcc || true)
  echo "vllm_env: venv=$VENV cuda_home=${CUDA_HOME:-none} ninja=${ninja:-MISSING} nvcc=${nvcc:-MISSING}"
  [ -n "$ninja" ] && [ -n "$nvcc" ]
}

# One line of versions: Python packages, NVIDIA driver, GPU.
vllm_env_versions() {
  local pkgs gpu
  pkgs=$("$VENV/bin/python" - <<'PY' 2> /dev/null
from importlib.metadata import PackageNotFoundError, version

out = []
for name in ("vllm", "torch", "triton", "flashinfer-python", "flashinfer-cubin", "apache-tvm-ffi"):
    try:
        out.append(f"{name}={version(name)}")
    except PackageNotFoundError:
        out.append(f"{name}=none")
print(" ".join(out))
PY
)
  gpu=$(nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2> /dev/null | head -1)
  echo "versions: ${pkgs:-unknown} gpu=[${gpu:-unknown}] nvcc=$(nvcc --version 2> /dev/null | grep -o 'release [0-9.]*' | cut -d' ' -f2)"
}
