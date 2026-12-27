#!/bin/bash
# First job of the Triton study: record what the node actually is, build the
# CUDA kernel, and run every kernel test. Preemptible queue, single GPU.
#
#   mkdir -p logs && sbatch scripts/cluster/probe.sbatch
#   sbatch --partition=gpu-h100 --gres=gpu:h100:1 scripts/cluster/probe.sbatch
#
#SBATCH --job-name=triton-probe
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail          # not -e: a failing stage must not hide the later ones
module load cuda/12.9.1
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} code $(git rev-parse --short HEAD 2>/dev/null || echo rsync)"

for t in probe build test-all; do
    echo; echo "########## $t ##########"
    bash scripts/cluster/targets.sh "$t"; echo "<<< $t exit=$?"
done
echo JOB_DONE
