#!/usr/bin/env bash
# Pull experiment artifacts (logs, signals, diagnostics, run_stats) from
# Thunder Compute instance 1 to a local mirror so the data survives the
# shared GPU / shared instance running other jobs (e.g. reverse-extractability).
#
# Sources:
#   - /ephemeral/vgmia/artifacts/   (P1 corpus, P2 signals, P2.5/P2.6 diagnostics, log files)
#
# Destinations:
#   - $LOCAL_MIRROR (default: ./local_mirror/instance1/artifacts/) — cumulative snapshot
#   - $LOCAL_TIMED  (default: ./local_mirror/instance1/snapshots/<UTC ts>/) — small, fast snapshot of just the JSON/log digests
#
# Usage:
#   bash scripts/pull_instance1_metrics.sh         # one-shot incremental sync
#   bash scripts/pull_instance1_metrics.sh --watch # loop every 5 min until ctrl-c
#
# Re-runnable. Uses rsync --partial --append-verify so log appends are cheap.

set -euo pipefail

INSTANCE_USER=${INSTANCE_USER:-ubuntu}
INSTANCE_HOST=${INSTANCE_HOST:-216.81.200.234}
INSTANCE_PORT=${INSTANCE_PORT:-31633}
INSTANCE_KEY=${INSTANCE_KEY:-$HOME/.thunder/keys/xa3es085}
REMOTE_ROOT=${REMOTE_ROOT:-/ephemeral/vgmia/artifacts}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_MIRROR="${LOCAL_MIRROR:-$REPO_ROOT/local_mirror/instance1/artifacts}"
LOCAL_TIMED="${LOCAL_TIMED:-$REPO_ROOT/local_mirror/instance1/snapshots}"

SSH_OPTS="-i $INSTANCE_KEY -p $INSTANCE_PORT -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10"
# macOS default rsync (2.6.9) lacks --info; stay portable with -v + --stats.
RSYNC_VERBOSITY=${RSYNC_VERBOSITY:---stats}

mkdir -p "$LOCAL_MIRROR" "$LOCAL_TIMED"

sync_once() {
  local stamp
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  echo "[$(date -u +%FT%TZ)] sync from $INSTANCE_USER@$INSTANCE_HOST:$REMOTE_ROOT -> $LOCAL_MIRROR"

  # Cumulative incremental mirror of the whole artifacts tree.
  rsync -az --partial $RSYNC_VERBOSITY \
    -e "ssh $SSH_OPTS" \
    "$INSTANCE_USER@$INSTANCE_HOST:$REMOTE_ROOT/" \
    "$LOCAL_MIRROR/"

  # Lightweight timestamped snapshot of just JSON/log digests (so each run keeps
  # an immutable record, while large parquet/npz live in $LOCAL_MIRROR only once).
  local snap_dir="$LOCAL_TIMED/$stamp"
  mkdir -p "$snap_dir"
  ssh $SSH_OPTS "$INSTANCE_USER@$INSTANCE_HOST" \
    "cd $REMOTE_ROOT && \
     find . -maxdepth 3 \( -name '*.json' -o -name '*.log' -o -name '*.pid' \) -print0 \
       | xargs -0 -I{} sh -c 'echo \"== {} ==\"; wc -c {} 2>/dev/null; tail -c 4096 {}'" \
    > "$snap_dir/digest.txt" 2>"$snap_dir/digest.err" || true
  ssh $SSH_OPTS "$INSTANCE_USER@$INSTANCE_HOST" \
    "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv 2>/dev/null; \
     echo ---PROCS---; ps -ef | grep -E 'python|run_day2|extract_signals|p2_|p3_|p4_' | grep -v grep" \
    > "$snap_dir/host_state.txt" 2>&1 || true

  echo "[$(date -u +%FT%TZ)] snapshot at $snap_dir"
}

if [[ "${1:-}" == "--watch" ]]; then
  interval=${WATCH_INTERVAL:-300}
  echo "Watch mode: pulling every ${interval}s. Ctrl-C to stop."
  while true; do
    sync_once || echo "[warn] sync failed; will retry"
    sleep "$interval"
  done
else
  sync_once
fi
