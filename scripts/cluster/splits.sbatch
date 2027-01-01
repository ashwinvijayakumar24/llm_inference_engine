#!/bin/bash
# Split-count sweep for kernel A (prediction P6). Triton only, so no CMake build.
# Submit from a git clone at a pushed commit.
#
#   mkdir -p logs && sbatch scripts/cluster/splits.sbatch                               # A100
#   sbatch --partition=gpu-h200 --gres=gpu:h200:1 scripts/cluster/splits.sbatch
#   sbatch --partition=gpu-h100 --gres=gpu:h100:1 scripts/cluster/splits.sbatch
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:1 scripts/cluster/splits.sbatch
#   SPLITS_ARGS="--L 8192 16384 32768 --modes dot16" sbatch --export=ALL scripts/cluster/splits.sbatch
#
#SBATCH --job-name=triton-splits
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
module load cuda/12.9.1
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} code $(git rev-parse HEAD) dirty=$(git status --porcelain -uno | wc -l)"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
bash scripts/cluster/targets.sh test-triton || echo "TESTS FAILED: numbers below are not to be published"
bash scripts/cluster/targets.sh test-paged || echo "PAGED TESTS FAILED"
bash scripts/cluster/targets.sh splits-smoke; echo "<<< smoke exit=$?"
bash scripts/cluster/targets.sh splits; echo "<<< splits exit=$?"
echo JOB_DONE
