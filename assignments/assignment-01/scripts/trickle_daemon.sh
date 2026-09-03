#!/usr/bin/env bash
# Login-node helper: wait for SLURM to be reachable, then keep calling
# scripts/submit_sweep.sh every INTERVAL seconds so the CC2/CC3 sweep
# trickles in under the 6-job QOS cap. Exits once every run is done or
# queued (or after MAX_HOURS). Pure squeue/sbatch polling -- no compute --
# so it's fine to leave running on the login node:
#
#     nohup bash scripts/trickle_daemon.sh > checkpoints/trickle.log 2>&1 &
#     disown
#
# Check progress:  tail -f checkpoints/trickle.log
# Stop early:      pkill -f trickle_daemon.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

INTERVAL="${INTERVAL:-600}"
MAX_HOURS="${MAX_HOURS:-48}"
deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))

echo "[$(date)] trickle daemon start (interval ${INTERVAL}s, max ${MAX_HOURS}h)"

# 1) wait for the controller to answer
until squeue --me >/dev/null 2>&1; do
  echo "[$(date)] SLURM not reachable yet -- retrying in 120s"
  sleep 120
  [ "$(date +%s)" -gt "$deadline" ] && { echo "deadline hit while waiting for SLURM"; exit 1; }
done
echo "[$(date)] SLURM is up"

# 2) trickle
while :; do
  out="$(bash scripts/submit_sweep.sh 2>&1)"
  echo "[$(date)]"
  echo "$out" | sed 's/^/   /'
  if ! grep -q "PENDING" <<< "$out"; then
    echo "[$(date)] nothing left pending -- daemon exiting"
    break
  fi
  [ "$(date +%s)" -gt "$deadline" ] && { echo "[$(date)] deadline hit -- exiting"; break; }
  sleep "$INTERVAL"
done
