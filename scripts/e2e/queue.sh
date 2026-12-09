#!/usr/bin/env bash
# Formal end-to-end runs, one after another: 4 groups x 2 seeds x 20 steps (12-09 plan, scaled down from
# 3 seeds x 30 steps to fit ~15 h). Seed-major order, so a cut-short queue still has whole seeds.
# Usage: bash scripts/e2e/queue.sh [WAIT_FOR_FILE]   (starts once that file exists, e.g. a previous run's end)
set -u
cd "$(dirname "$0")/../.."
exec 9>artifacts/e2e-queue.lock; flock -n 9 || { echo "queue already running"; exit 0; }  # one queue only
[ -n "${1:-}" ] && until [ -f "$1" ]; do sleep 30; done
plan=4:g1_down:60,8:kill_runc_worker:5,12:redis_restart:2,16:k1_down:90
for seed in 42 43; do
    for group in A B C D; do
        echo "$(date +%FT%T) start $group s$seed" >>artifacts/e2e-queue.log
        bash scripts/e2e/run_e2e.sh "$group" "$seed" 20 "$plan" >"artifacts/e2e-queue-$group-s$seed.log" 2>&1 9>&-  # the lock stays with the queue
        echo "$(date +%FT%T) end $group s$seed exit=$?" >>artifacts/e2e-queue.log
        [ -f artifacts/e2e-queue.STOP ] && exit 0
        sleep 60
    done
done
