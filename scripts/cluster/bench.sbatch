#!/bin/bash
# Recorded benchmark run for the Triton study. Submit from a git clone at a
# pushed commit (never from the dev folder), so every result names its code.
# Every implementation runs in THIS job on THIS node: numbers from different
# nodes are not comparable.
#
#   mkdir -p logs && sbatch scripts/cluster/bench.sbatch                               # A100
#   sbatch --partition=gpu-h100 --gres=gpu:h100:1 scripts/cluster/bench.sbatch
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:1 --mem=48G scripts/cluster/bench.sbatch
#   BENCH_ARGS="--resume bench/results/triton_attn/<file>.csv" sbatch --export=ALL scripts/cluster/bench.sbatch
#
#SBATCH --job-name=triton-bench
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
module load cuda/12.9.1
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} code $(git rev-parse HEAD) dirty=$(git status --porcelain -uno | wc -l)"
bash scripts/cluster/targets.sh build
bash scripts/cluster/targets.sh test-all || echo "TESTS FAILED: numbers below are not to be published"
bash scripts/cluster/targets.sh bench
echo JOB_DONE
