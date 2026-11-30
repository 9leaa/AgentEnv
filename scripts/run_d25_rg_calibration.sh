#!/usr/bin/env bash
# 2026-11-25 calibration of the generated easier reasoning_gym sets (352 questions = 11 type/level cells x 32),
# R1 wording (chosen by the calibration rule) and no-tool, 4 samples each, base Qwen3-1.7B, no training, no faults.
# Same collection settings as run_d25_calibration.sh. Waits until the execution-layer queue has finished.
# Run inside tmux agentenv-d25-rgcal:  bash scripts/run_d25_rg_calibration.sh
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/d25-rg-calibration"
deps="$root/artifacts/d24/r1-full-screen/judge-deps"
screen="$root/artifacts/d24/r1-full-screen"
upstream=("$screen"/upstream/R1-Code-Interpreter-*/Search-R1)
py=third_party/verl/.venv/bin/python
cap=768
exec 9>"$out/lock"
flock -n 9
variant=preflight
trap 'printf "FAILED %s line=%s\n" "$variant" "$LINENO" > "$out/STATUS"' ERR
mkdir -p "$out/graded"

echo "WAITING_LAYER_QUEUE" > "$out/STATUS"
until grep -qE "^(DONE|FAILED)" "$root/artifacts/d24/d25-layer/STATUS" 2>/dev/null; do sleep 60; done
for variant in r1 notool; do
    tag=d25-rgcal-$variant
    run="$root/artifacts/d3/$tag"
    if ! grep -q '^EXIT 0 ' "$run/status" 2>/dev/null; then
        echo "WAITING_GPU $variant" > "$out/STATUS"
        until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do
            sleep 20
        done
        echo "COLLECTING $variant" > "$out/STATUS"
        notool=0
        if [ "$variant" = notool ]; then notool=1; fi
        AGENTENV_EVAL_NO_TOOLS=$notool MAX_RESPONSE_LENGTH=1024 bash scripts/run_d24_tool_eval.sh "$tag" 42 "" \
            "actor_rollout_ref.model.path=$root/models/Qwen3-1.7B-70d244cc" \
            ++data.apply_chat_template_kwargs.enable_thinking=false \
            actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
            actor_rollout_ref.actor.fsdp_config.param_offload=true actor_rollout_ref.actor.use_kl_loss=false \
            actor_rollout_ref.rollout.multi_turn.format=hermes \
            actor_rollout_ref.rollout.multi_turn.max_assistant_turns=6 \
            actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
            actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=true \
            actor_rollout_ref.rollout.val_kwargs.temperature=1.0 data.val_batch_size=5 \
            "data.max_prompt_length=$cap" "actor_rollout_ref.rollout.max_model_len=$((cap + 1024))" \
            "data.val_files=['$out/$variant.parquet']" \
            "reward.custom_reward_function.path=$root/rewards/r1_collect.py" > "$out/$variant.log" 2>&1
        bash scripts/d13/cleanup.sh ssd > "$out/$variant.cleanup.log" 2>&1 || true
    fi
    if [ "$variant" = notool ]; then             # the no-tool prompts must not carry the tool block
        "$py" -c 'import json,sys; rows=[json.loads(l) for l in open(sys.argv[1])]; bad=sum("# Tools" in r["input"] for r in rows); print("notool rows with a tool block:", bad); sys.exit(bad>0)' \
            "$run/validation/0.jsonl"
    fi
    echo "GRADING $variant" > "$out/STATUS"
    "$py" -I scripts/grade_d25_rg.py "$deps" "$out/$variant.parquet" "$run" "$variant" > "$out/graded/$variant.json.tmp"
    mv "$out/graded/$variant.json.tmp" "$out/graded/$variant.json"
done
echo "SUMMARIZING" > "$out/STATUS"
"$py" scripts/summarize_d25_calibration.py "$out" > "$out/summary.json"
echo "DONE" > "$out/STATUS"
