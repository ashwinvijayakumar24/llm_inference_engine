#!/bin/bash
# Edit-and-run loop for code that cannot run on a Mac.
#
# One GPU job sits in the DEV folder and waits. Each time the file
# dev_out/trigger changes, it runs the target named inside it (a name from
# scripts/pace/targets.sh) and writes dev_out/<n>.log, then dev_out/<n>.done
# holding the exit code. scripts/dev_sync.sh on the Mac drives it.
#
# The job gives the GPU back after IDLE_LIMIT seconds without a trigger.
# Submit from the dev folder, never from the clone that benchmark jobs use:
#
#   cd ~/ps-simpliearn-0/lie-dev && mkdir -p logs dev_out && sbatch scripts/pace/dev_watch.sbatch
#
#SBATCH --job-name=triton-dev
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
module load cuda/12.9.1
cd "$SLURM_SUBMIT_DIR"
mkdir -p dev_out
IDLE_LIMIT="${IDLE_LIMIT:-1800}"
trap 'echo "stopping on signal"; echo stopped > dev_out/watcher.state; exit 0' TERM INT

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "ready $(hostname) job $SLURM_JOB_ID" > dev_out/watcher.state
last=""; idle=0
while true; do
    cur="$(cat dev_out/trigger 2>/dev/null || true)"       # "<n> <target>"
    if [ -n "$cur" ] && [ "$cur" != "$last" ]; then
        last="$cur"; idle=0
        n="${cur%% *}"; target="${cur#* }"
        echo "[$(date +%T)] run $n: $target"
        bash scripts/pace/targets.sh "$target" > "dev_out/$n.log" 2>&1
        echo $? > "dev_out/$n.done"
    else
        sleep 2; idle=$((idle + 2))
        if [ "$idle" -ge "$IDLE_LIMIT" ]; then
            echo "idle for ${IDLE_LIMIT}s, releasing the GPU"; echo idle-exit > dev_out/watcher.state; exit 0
        fi
    fi
done
