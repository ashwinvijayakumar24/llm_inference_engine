#!/bin/bash
# Named things a GPU job can run. Used by probe.sbatch and by dev_watch.sbatch.
# A fixed list, so the watcher only ever runs a command written in this file.
#
#   bash scripts/cluster/targets.sh <target>
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/cluster/env.sh

target="${1:-}"
case "$target" in
  probe)
      echo "== node =="; hostname; date -Is
      nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
      echo "== toolchain =="
      (gcc --version | head -1) 2>&1; (nvcc --version | tail -1) 2>&1; (cmake --version | head -1) 2>&1
      echo "== python =="
      "$PY" - <<'PYEOF'
import torch, importlib.metadata as md
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
for p in ("triton", "flashinfer-python"):
    try: print(p, md.version(p))
    except Exception as e: print(p, "MISSING", e)
if torch.cuda.is_available():
    x = torch.randn(1024, 1024, device="cuda"); print("gpu matmul ok", float((x @ x).sum()) != 0)
PYEOF
      echo "== Nsight Compute: can an ordinary user read hardware counters? =="
      if command -v ncu >/dev/null 2>&1; then
          ncu --version | head -2
          ncu --set default -o /tmp/ncu_probe_$$ "$PY" -c \
              "import torch; x=torch.randn(4096,4096,device='cuda'); (x@x).sum().item()" 2>&1 | tail -15
      else
          echo "ncu not on PATH after module load"
      fi
      ;;
  build)        export PATH="$ENV_DIR/bin:$PATH"      # cmake comes from the environment
                # One binary for A100 (80), L40S (89) and H100/H200 (90): jobs on different
                # GPU types share this build folder, so a per-node build would let one job
                # replace the binary another job is using.
                CUDA_ARCH="${CUDA_ARCH:-80;89;90}" \
                    bash scripts/build_kernels.sh ;;
  test-cuda)    "$PY" -m pytest tests/test_attention_kernel.py -q -m "not slow" ;;
  test-triton)  "$PY" -m pytest tests/test_attention_triton.py -q -x -s ;;
  test-paged)   "$PY" -m pytest tests/test_attention_paged_emulation.py tests/test_attention_triton_paged.py -q -x -s ;;
  test-all)     "$PY" -m pytest tests/test_attention_tile_emulation.py tests/test_attention_kernel.py \
                    tests/test_attention_triton.py -q -m "not slow"
                rc=$?
                # Kernel B is the stretch goal: report it, but after kernel A's verdict.
                "$PY" -m pytest tests/test_attention_paged_emulation.py tests/test_attention_triton_paged.py -q -m "not slow" || rc=$?
                exit $rc ;;
  test-compile) "$PY" -m pytest tests/test_compile_utils.py -q -s ;;
  compile-smoke) "$PY" -m bench.bench_compile --smoke --random-weights --out-dir bench/results/compile/smoke ;;
  smoke)        "$PY" -m bench.bench_attn_triton --smoke --out-dir bench/results/triton_attn/smoke ;;
  bench)        "$PY" -m bench.bench_attn_triton ${BENCH_ARGS:-} ;;
  splits-smoke) "$PY" -m bench.bench_splits --smoke --out-dir bench/results/triton_attn/splits/smoke ;;
  splits)       "$PY" -m bench.bench_splits ${SPLITS_ARGS:-} ;;
  *)  echo "unknown target '$target'. Known: probe build test-cuda test-triton test-paged test-all test-compile compile-smoke smoke bench splits-smoke splits"; exit 2 ;;
esac
