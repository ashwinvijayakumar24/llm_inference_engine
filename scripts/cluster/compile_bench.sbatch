#!/bin/bash
# torch.compile study (step C4): the decode step eager, static, compiled, and
# compiled with CUDA graphs. Submit from a git clone at a pushed commit (never
# from the dev folder), so every result names its code. Every arm runs in THIS
# job on THIS node: numbers from different nodes are not comparable.
#
#   mkdir -p logs && sbatch scripts/cluster/compile_bench.sbatch                       # A100
#   sbatch --partition=gpu-h100 --gres=gpu:h100:1 scripts/cluster/compile_bench.sbatch
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:1 scripts/cluster/compile_bench.sbatch
#
# The benchmark runs with random weights unless told otherwise, so it needs no
# Hugging Face login. COMPILE_BENCH_ARGS replaces the arguments entirely:
#   COMPILE_BENCH_ARGS="" sbatch --export=ALL scripts/cluster/compile_bench.sbatch                    # real weights in ./weights
#   COMPILE_BENCH_ARGS="--random-weights --dump-code --L 128" sbatch --export=ALL scripts/cluster/compile_bench.sbatch
#   COMPILE_BENCH_ARGS="--random-weights --resume bench/results/compile/<file>.json" sbatch --export=ALL scripts/cluster/compile_bench.sbatch
#
#SBATCH --job-name=compile-bench
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail          # not -e: a failing stage must not hide the later ones
module load cuda/12.9.1
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster/env.sh
echo "job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} code $(git rev-parse HEAD) dirty=$(git status --porcelain -uno | wc -l)"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv

echo; echo "########## tests ##########"
"$PY" -m pytest tests/test_compile_utils.py -q -s || echo "TESTS FAILED: numbers below are not to be published"

echo; echo "########## smoke ##########"
"$PY" -m bench.bench_compile --smoke --random-weights --out-dir bench/results/compile/smoke
echo "<<< smoke exit=$?"

echo; echo "########## bench ##########"
"$PY" -m bench.bench_compile ${COMPILE_BENCH_ARGS---random-weights}
echo "<<< bench exit=$?"

# Kernel-launch counts need torch.profiler, and the profiler slows every later
# step in its process. So counts come from this second, separate run; the times
# it prints are NOT results.
echo; echo "########## kernel counts (timings in this part are inflated; do not use) ##########"
"$PY" -m bench.bench_compile ${COMPILE_BENCH_ARGS---random-weights} --profile-steps 5 \
    --reps 20 --warmup 5 --trials 1 --out-dir bench/results/compile/profiled
echo "<<< profiled exit=$?"
echo JOB_DONE
