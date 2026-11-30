#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out=artifacts/d24/qwen3-formal
mkdir -p "$out"
exec 9> "$out/lock"
flock -n 9
py=third_party/verl/.venv/bin/python

plan() {
    local seed policy anchor tag
    for seed in 42 43 44 45 46; do
        order=(mask_only exclude_min_k)
        if [ "$(( seed % 2 ))" -eq 1 ]; then
            order=(exclude_min_k mask_only)
        fi
        anchor="d24-qwen3-formal-${order[0]}-r20-s$seed"
        if [ "$seed" = 42 ]; then
            anchor=d24-qwen3-lora-cal-r20
        fi
        for policy in "${order[@]}"; do
            tag="d24-qwen3-formal-$policy-r20-s$seed"
            printf '%s\t%s\t20\t%s\t%s\n' "$tag" "$policy" "$seed" "$anchor"
        done
    done
    for seed in 42 43 44; do
        anchor="d24-qwen3-formal-mask_only-r20-s$seed"
        case "$seed" in
            42) anchor=d24-qwen3-lora-cal-r20 ;;
            43) anchor=d24-qwen3-formal-exclude_min_k-r20-s43 ;;
        esac
        printf 'd24-qwen3-formal-mask_only-r0-s%s\tmask_only\t0\t%s\t%s\n' "$seed" "$seed" "$anchor"
    done
}

plan > "$out/plan.tsv"
if [ "${1:-}" = --plan ]; then cat "$out/plan.tsv"; exit; fi

accepted=0
tag=preflight
trap 'printf "FAILED %s/13 %s line=%s\n" "$accepted" "$tag" "$LINENO" > "$out/STATUS"' ERR
status() { printf '%s\n' "$*" > "$out/STATUS"; }

status PREFLIGHT
"$py" scripts/summarize_d24_qwen3_formal.py --preflight "$root"
while IFS=$'\t' read -r tag policy rate seed anchor; do
    run="artifacts/d3/$tag"
    fraction=0
    if [ "$rate" = 20 ]; then fraction=0.20; fi
    if [ ! -f "$run/status" ] || ! grep -q '^EXIT 0 ' "$run/status"; then
        status "WAITING_GPU $accepted/13 $tag"
        while :; do
            if processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; then
                break
            fi
            sleep 20
        done
        init=()
        if [ "$anchor" != "$tag" ]; then
            path="$root/checkpoints/grpo_d3_$anchor/global_step_0"
            test -s "$path/actor/model_world_size_1_rank_0.pt"
            init=(trainer.resume_mode=resume_path "trainer.resume_from_path=$path"
                  trainer.del_local_ckpt_after_load=false 'actor_rollout_ref.actor.checkpoint.load_contents=[model]')
        fi
        status "RUNNING $accepted/13 $tag"
        bash scripts/run_d24_qwen3_lora.sh "$tag" 60 "$policy" "$fraction" "$seed" -1 1e-5 "${init[@]}" \
            > "$out/$tag.log" 2>&1
    fi
    status "AUDITING $accepted/13 $tag"
    "$py" scripts/audit_d24_qwen3_lora.py "$root" "$tag" 60 128 "$fraction" "$policy" \
        > "$out/$tag.audit.json" 2> "$out/$tag.audit.err"
    "$py" scripts/summarize_d24_qwen3_formal.py --accept "$root" "$tag" \
        > "$out/$tag.pair.json" 2> "$out/$tag.pair.err"
    accepted=$((accepted + 1))
    if ! awk -v tag="$tag" '$2 == tag {seen=1} END {exit !seen}' "$out/progress.log" 2>/dev/null; then
        printf '%s %s %s/13\n' "$(date -Is)" "$tag" "$accepted" >> "$out/progress.log"
    fi
done < "$out/plan.tsv"
test "$accepted" -eq 13
status "SUMMARIZING 13/13"
"$py" scripts/summarize_d24_qwen3_formal.py --report "$root" > "$out/summary.json" 2> "$out/summary.err"
status "DONE 13/13"
