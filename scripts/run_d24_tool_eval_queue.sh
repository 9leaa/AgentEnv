#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out=artifacts/d24/modular-eval
mkdir -p "$out"
exec 9> "$out/lock"
flock -n 9

{
    printf 'd24-modular-eval-base\tbase\t-\t42\t0\n'
    for seed in 43 44; do
        printf 'd24-modular-eval-base-s%s\tbase\t-\t%s\t0\n' "$seed" "$seed"
    done
    awk -F '\t' 'BEGIN {OFS="\t"} {print "d24-modular-eval-" $1, $2, $3, $4, 60}' \
        artifacts/d24/coverage-queue/plan.tsv
} > "$out/plan.tsv"

done_count=0
while IFS=$'\t' read -r tag policy rate seed step; do
    run="artifacts/d3/$tag"
    if [ ! -f "$run/status" ] || ! grep -q '^EXIT 0 ' "$run/status"; then
        printf 'WAITING_GPU %s/18 %s\n' "$done_count" "$tag" > "$out/STATUS"
        while :; do
            if processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; then
                break
            fi
            sleep 15
        done
        checkpoint=
        if [ "$step" = 60 ]; then
            checkpoint="$root/checkpoints/grpo_d3_${tag#d24-modular-eval-}/global_step_60"
        fi
        printf 'RUNNING %s/18 %s\n' "$done_count" "$tag" > "$out/STATUS"
        if ! bash scripts/run_d24_tool_eval.sh "$tag" "$seed" "$checkpoint" > "$out/$tag.log" 2>&1; then
            printf 'FAILED %s/18 %s\n' "$done_count" "$tag" > "$out/STATUS"
            exit 1
        fi
    fi
    if [ ! -s "$run/validation/$step.jsonl" ]; then
        printf 'MISSING_VALIDATION %s/18 %s\n' "$done_count" "$tag" > "$out/STATUS"
        exit 1
    fi
    done_count=$((done_count + 1))
    printf '%s %s %s/18\n' "$(date -Is)" "$tag" "$done_count" >> "$out/progress.log"
done < "$out/plan.tsv"

printf 'DONE %s/18\n' "$done_count" > "$out/STATUS"
test "$done_count" -eq 18
