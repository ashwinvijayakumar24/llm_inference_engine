# Shared settings for every PACE script in the Triton study. Source it; do not run it.
#
#   source scripts/pace/env.sh
#
# Caches are pointed at project storage on purpose: Triton's default
# (~/.triton/cache) and torch.compile's both live in the 20 GB home folder.

STORE="${STORE:-$HOME/ps-simpliearn-0}"
ENV_DIR="${ENV_DIR:-$STORE/envs/triton-lab}"
PY="$ENV_DIR/bin/python"

export TRITON_CACHE_DIR="$STORE/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$STORE/.cache/torchinductor"
export FLASHINFER_WORKSPACE_BASE="$STORE"     # FlashInfer appends .cache/flashinfer itself (flashinfer/jit/env.py)
export HF_HOME="$STORE/.hf_cache"
export PIP_CACHE_DIR="$STORE/.cache/pip"
export PYTHONUNBUFFERED=1
export TRITON_PRINT_AUTOTUNING=1
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$PIP_CACHE_DIR"
