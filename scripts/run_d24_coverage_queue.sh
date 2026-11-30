#!/usr/bin/env bash
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root" || exit 1

plan() {
    for rate in 20 0 65; do
        for seed in 42 43 44; do
            order=(mask_only exclude_min_k)
            if [ "$rate" -eq 0 ]; then
                order=(mask_only)
            elif [ "$seed" -eq 43 ]; then
                order=(exclude_min_k mask_only)
            fi
            for policy in "${order[@]}"; do
                printf 'd24-tools-%s-r%s-s%s\t%s\t%s\t%s\n' "$policy" "$rate" "$seed" "$policy" "$rate" "$seed"
            done
        done
    done
}

if [ "${1:-}" = --plan ]; then plan; exit; fi

out=artifacts/d24/coverage-queue
mkdir -p "$out" || exit 1
exec 9> "$out/lock"
flock -n 9 || exit 1
plan > "$out/plan.tsv"

status() { printf '%s\n' "$*" > "$out/STATUS"; }
log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$out/progress.log"; }
wait_gpu() {
    local processes
    while :; do
        if processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; then
            return 0
        fi
        sleep 30
    done
}

status WAITING_CALIBRATION
while tmux has-session -t =agentenv-d24-main-cal 2>/dev/null; do sleep 15; done
if ! python3 scripts/audit_d24_coverage.py artifacts/d3/d24-coverage-calibration-r20-01 10 0.2 > "$out/calibration.json"; then
    status CALIBRATION_FAILED
    exit 1
fi

accepted=0
failed=0
declare -A successful
while IFS=$'\t' read -r tag policy rate seed; do
    fraction=0
    if [ "$rate" -gt 0 ]; then fraction="0.$rate"; fi
    run_dir="artifacts/d3/$tag"
    status "WAITING_GPU $accepted/15 $tag"
    if [ ! -d "$run_dir" ]; then
        wait_gpu
        status "RUNNING $accepted/15 $tag"
        log "Starting $tag"
        if ! bash scripts/run_d24_policy.sh "$tag" 60 "$policy" "$fraction" "$seed" \
            "$root/artifacts/d24/gsm8k_tool_modular_1024.parquet" > "$out/$tag.log" 2>&1; then
            failed=$((failed + 1))
            log "Training failed: $tag"
            continue
        fi
    fi
    if ! python3 scripts/audit_d24_coverage.py "$run_dir" 60 "$fraction" "$policy" > "$out/$tag.audit.json" 2> "$out/$tag.audit.err"; then
        failed=$((failed + 1))
        log "Audit failed: $tag"
        continue
    fi
    accepted=$((accepted + 1))
    successful["$rate:$seed:$policy"]=$run_dir
    log "Accepted $tag ($accepted/15)"

    mask=${successful["$rate:$seed:mask_only"]:-}
    exclude=${successful["$rate:$seed:exclude_min_k"]:-}
    if [ -n "$mask" ] && [ -n "$exclude" ]; then
        if ! python3 scripts/audit_d24_coverage.py --pair "$mask" "$exclude" > "$out/pair-r$rate-s$seed.json"; then
            failed=$((failed + 1))
            log "Pair audit failed: rate=$rate seed=$seed"
        fi
    fi
done < "$out/plan.tsv"

status "DONE accepted=$accepted failed_checks_or_runs=$failed"
test "$accepted" -eq 15 && test "$failed" -eq 0
