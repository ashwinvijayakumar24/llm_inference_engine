#!/bin/bash
# Nsight Compute on the decode-attention kernels: what limits each one?
# Collects hardware counters for the Triton kernels in their three product
# modes at one size, and saves the full text report next to the benchmark
# results. Settles prediction P8 (can an ordinary user read the counters?).
#
#   mkdir -p logs && sbatch scripts/cluster/ncu_attn.sbatch                     # A100
#   sbatch --partition=gpu-h200 --gres=gpu:h200:1 scripts/cluster/ncu_attn.sbatch
#   NCU_B=64 NCU_L=8192 sbatch --export=ALL scripts/cluster/ncu_attn.sbatch
#
#SBATCH --job-name=triton-ncu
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

set -uo pipefail
module load cuda/12.9.1
cd "$SLURM_SUBMIT_DIR"
source scripts/cluster/env.sh
echo "job $SLURM_JOB_ID qos ${SLURM_JOB_QOS:-?} code $(git rev-parse HEAD) dirty=$(git status --porcelain -uno | wc -l)"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
ncu --version | head -2

B="${NCU_B:-16}"; L="${NCU_L:-8192}"
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | awk '{print tolower($NF)}')"
out="bench/results/triton_attn/ncu/$(date +%Y%m%d_%H%M%S)_${gpu}_B${B}_L${L}"
mkdir -p "$out"

for impl in triton_a triton_a_dot16 triton_a_dot32; do
    echo; echo "########## $impl ##########"
    # Compile first, outside the profiler, so the profiled run only launches.
    "$PY" -m bench.profile_attn_triton --impl "$impl" --B "$B" --L "$L" --calls 1
    # Only the Triton kernels, and only the last call's launches of each.
    ncu --set full -k regex:'_partial|_combine' --launch-skip 2 --launch-count 2 \
        -o "/tmp/ncu_${SLURM_JOB_ID}_$impl" \
        "$PY" -m bench.profile_attn_triton --impl "$impl" --B "$B" --L "$L" --calls 3 2>&1 | tail -8
    echo "<<< ncu exit=$?"
    ncu --import "/tmp/ncu_${SLURM_JOB_ID}_$impl.ncu-repz" --page details > "$out/$impl.txt" 2>&1
    echo "<<< report exit=$? lines=$(wc -l < "$out/$impl.txt")"
    grep -E "^  [A-Za-z_]|Duration|Memory Throughput|DRAM Throughput|Max Bandwidth|Compute \(SM\)|Executed Ipc|Issue Slot Util|Registers Per Thread|Shared Memory Config|Achieved Occupancy|Theoretical Occupancy|L1/TEX Hit|L2 Hit|Block Size|Grid Size|Threads  |Waves Per SM|Dynamic Shared|Stall|Branch" "$out/$impl.txt" | head -80
done
echo JOB_DONE
