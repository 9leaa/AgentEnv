#!/usr/bin/env bash
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root" || exit 1

plan() {
    for seed in 42 43 44; do
        case "$seed" in
            42) order=(mask_only exclude_min_k exclude) ;;
            43) order=(exclude exclude_min_k mask_only) ;;
            44) order=(exclude_min_k mask_only exclude) ;;
        esac
        for policy in "${order[@]}"; do
            for rate in 0.1 0; do
                label=0
                if [ "$rate" = 0.1 ]; then label=10; fi
                tag="d24-matrix-${policy}-r${label}-s${seed}"
                case "$seed:$rate:$policy" in
                    42:0.1:mask_only) tag=d24-formal-mask-r10-s42-v2 ;;
                    42:0.1:exclude_min_k) tag=d24-formal-exclude-r10-s42-v2 ;;
                esac
                printf '%s\t%s\t%s\t%s\n' "$tag" "$policy" "$rate" "$seed"
            done
        done
    done
}

if [ "${1:-}" = --plan ]; then plan; exit; fi

out=artifacts/d24/policy-queue
mkdir -p "$out" || exit 1
exec 9> "$out/lock"
flock -n 9 || exit 1
plan > "$out/plan.tsv"

log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$out/progress.log"; }
status() { printf '%s\n' "$*" > "$out/STATUS"; }

status WAITING_FIRST_PAIR
while tmux has-session -t =agentenv-d24-formal 2>/dev/null; do sleep 20; done

wait_gpu() {
    local processes
    while :; do
        if processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; then
            return 0
        fi
        sleep 30
    done
}

completed=0
failed=0
declare -A accepted
while IFS=$'\t' read -r original policy rate seed; do
    tag=$original
    run_dir="artifacts/d3/$tag"
    logfile="$out/$tag.log"
    status "AUDITING_OR_WAITING ${completed}/18 $tag"
    if [ -d "$run_dir" ] && ! grep -q '^EXIT 0 ' "$run_dir/status" 2>/dev/null; then
        tag="$original-retry-$(date -u +%Y%m%dT%H%M%SZ)"
        run_dir="artifacts/d3/$tag"
        log "Previous $original did not finish successfully; preserving it and using $tag"
    fi
    if [ ! -d "$run_dir" ]; then
        wait_gpu
        status "RUNNING ${completed}/18 $tag"
        log "Starting $tag policy=$policy rate=$rate seed=$seed"
        if ! bash scripts/run_d24_policy.sh "$tag" 60 "$policy" "$rate" "$seed" > "$logfile" 2>&1; then
            failed=$((failed + 1))
            log "Training failed: $tag (see $logfile)"
            continue
        fi
    fi
    if ! python3 scripts/audit_d24_pilots.py "$run_dir" > "$out/$tag.audit.txt" 2>&1; then
        failed=$((failed + 1))
        log "Audit failed: $tag (see $out/$tag.audit.txt)"
        continue
    fi
    completed=$((completed + 1))
    accepted["$seed:$rate:$policy"]=$run_dir
    log "Accepted $tag ($completed/18)"
done < "$out/plan.tsv"

for seed in 42 43 44; do
    for rate in 0 0.1; do
        mask=${accepted["$seed:$rate:mask_only"]:-}
        [ -n "$mask" ] || continue
        for policy in exclude exclude_min_k; do
            peer=${accepted["$seed:$rate:$policy"]:-}
            [ -n "$peer" ] || continue
            if ! python3 scripts/audit_d24_pilots.py "$mask" "$peer" > "$out/pair-$seed-$rate-$policy.audit.txt" 2>&1; then
                failed=$((failed + 1))
                log "Paired fault assignments differ: seed=$seed rate=$rate policy=$policy"
            fi
        done
    done
done

status "DONE accepted=$completed failed_checks_or_runs=$failed"
test "$completed" -eq 18 && test "$failed" -eq 0
