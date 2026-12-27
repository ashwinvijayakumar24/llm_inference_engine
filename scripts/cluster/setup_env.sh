#!/bin/bash
# Build the Python environment for the Triton study. Run on the cluster LOGIN node
# (downloads only; nothing heavy executes here).
#
#   bash scripts/cluster/setup_env.sh              # torch from the default CUDA build
#   TORCH_CUDA=cu134 bash scripts/cluster/setup_env.sh
#
# Pins: torch 2.16.0 pins triton 3.9.0, the version kernels/attn_triton.py was
# written against. If the node driver is too old for CUDA 13.x wheels (the probe
# job reports the driver), use TORCH_VERSION=2.14.0 with its matching build and
# re-check the Triton API notes in docs/triton/FINDINGS.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/cluster/env.sh

TORCH_VERSION="${TORCH_VERSION:-2.16.0}"
TORCH_CUDA="${TORCH_CUDA:-cu132}"
FLASHINFER_VERSION="${FLASHINFER_VERSION:-0.7.8}"

if [ -x "$PY" ]; then
    echo "Environment already exists at $ENV_DIR; not modifying it (a job may be using it)."
    echo "Remove it yourself, or set ENV_DIR to a new path, to rebuild."
    exit 1
fi

module load anaconda3
conda create -y -p "$ENV_DIR" python=3.12
"$PY" -m pip install --upgrade pip
"$PY" -m pip install "torch==$TORCH_VERSION" --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
"$PY" -m pip install "flashinfer-python==$FLASHINFER_VERSION" pytest numpy cmake ninja
"$PY" -m pip install -e . --no-deps
"$PY" -m pip install safetensors tokenizers transformers huggingface_hub

"$PY" - <<'PYEOF'
import importlib.metadata as md
for p in ("torch", "triton", "flashinfer-python", "numpy", "pytest"):
    print(f"{p:20s} {md.version(p)}")
PYEOF
"$PY" -m pip freeze > "$ENV_DIR/pip-freeze.txt"
echo "ENV_DONE: $ENV_DIR  (freeze: $ENV_DIR/pip-freeze.txt)"
