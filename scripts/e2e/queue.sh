#!/usr/bin/env bash
# Formal end-to-end runs, one after another: 4 groups x 2 seeds x 20 steps (12-09 plan, scaled down from
# 3 seeds x 30 steps to fit the time). Seed-major order, so a cut-short queue still has whole seeds.
# Usage: bash scripts/e2e/queue.sh [WAIT_FOR_FILE]   (starts once that file exists, e.g. a previous run's end)
#   E2E_RUNS="B:42 C:42 ..." picks the runs (default: all eight). A run that ends HUNG (run_e2e.sh's stall
#   watch) is tried once more at the end of the queue.
set -u
cd "$(dirname "$0")/../.."
exec 9>artifacts/e2e-queue.lock; flock -n 9 || { echo "queue already running"; exit 0; }  # one queue only
[ -n "${1:-}" ] && until [ -f "$1" ]; do sleep 30; done
plan=4:g1_down:60,8:kill_runc_worker:5,12:redis_restart:2,16:k1_down:90
runs=${E2E_RUNS:-"A:42 B:42 C:42 D:42 A:43 B:43 C:43 D:43"}
retry=""
one() {  # GROUP SEED; prints HUNG if the run stalled
    echo "$(date +%FT%T) start $1 s$2" >>artifacts/e2e-queue.log
    bash scripts/e2e/run_e2e.sh "$1" "$2" 20 "$plan" >"artifacts/e2e-queue-$1-s$2.log" 2>&1 9>&-  # lock stays here
    local code=$? dir
    dir=$(ls -td artifacts/d3/e2e-$1-s$2-* | head -1)
    echo "$(date +%FT%T) end $1 s$2 exit=$code${dir:+ dir=$dir}$([ -f "$dir/HUNG" ] && echo " HUNG")" >>artifacts/e2e-queue.log
    [ -f "$dir/HUNG" ] && echo HUNG
}
for run in $runs; do
    [ "$(one "${run%%:*}" "${run##*:}")" = HUNG ] && retry="$retry $run"
    [ -f artifacts/e2e-queue.STOP ] && exit 0
    sleep 60
done
for run in $retry; do
    one "${run%%:*}" "${run##*:}" >/dev/null
    [ -f artifacts/e2e-queue.STOP ] && exit 0
    sleep 60
done
