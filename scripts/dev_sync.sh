#!/bin/bash
# Mac side of the edit-and-run loop (see scripts/cluster/dev_watch.sbatch).
#
#   scripts/dev_sync.sh test-triton     # copy the working tree, run a target, print its log
#   scripts/dev_sync.sh --sync-only     # copy only
#
# Copies the working tree to a DEV-ONLY folder on the cluster. Recorded benchmarks never
# run from that folder; they run from a git clone at a pushed commit.
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE="${REMOTE:-pace}"
DEV="${DEV:-ps-simpliearn-0/lie-dev}"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"

rsync -az --delete -e "$SSH" \
    --exclude .git --exclude build --exclude weights --exclude teaching --exclude .claude \
    --exclude __pycache__ --exclude '*.egg-info' --exclude logs --exclude dev_out \
    --exclude bench/logs --exclude bench/results --exclude .pytest_cache \
    ./ "$REMOTE:$DEV/"
[ "${1:-}" = "--sync-only" ] && { echo synced; exit 0; }

target="${1:?target name, e.g. test-triton}"
n="$(date +%Y%m%d_%H%M%S)"
$SSH "$REMOTE" "cd $DEV && mkdir -p dev_out logs && cat dev_out/watcher.state 2>/dev/null; echo '$n $target' > dev_out/trigger"
echo "run $n ($target): waiting for the watcher job..."
$SSH "$REMOTE" "cd $DEV && for i in \$(seq 900); do [ -f dev_out/$n.done ] && break; sleep 2; done; \
    cat dev_out/$n.log 2>/dev/null; echo \"exit=\$(cat dev_out/$n.done 2>/dev/null || echo TIMEOUT)\""
mkdir -p bench/logs/dev
$SSH "$REMOTE" "cat $DEV/dev_out/$n.log" > "bench/logs/dev/$n.$target.log" 2>/dev/null || true
