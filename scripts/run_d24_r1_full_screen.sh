#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/r1-full-screen"
py=third_party/verl/.venv/bin/python
exec 9>"$out/lock"
flock -n 9
batch=preflight
trap 'printf "FAILED %s line=%s\n" "$batch" "$LINENO" > "$out/STATUS"' ERR

echo WAITING_FOR_CURRENT_SCREEN > "$out/STATUS"
while tmux has-session -t =agentenv-d24-r1-screen 2>/dev/null; do sleep 10; done
grep -qx SCREENED artifacts/d24/r1-screen/STATUS

python3 - "$out/manifest.json" > "$out/plan.tsv" <<'PY'
import json,sys
from pathlib import Path
for row in json.loads(Path(sys.argv[1]).read_text())["batches"]:
    print(f"{row['batch']:02d}", row["path"], row["prompts"], row["prompt_limit"], sep="\t")
PY

while IFS=$'\t' read -r batch file prompts cap; do
    tag=d24-r1-screen-full-b$batch
    run="$root/artifacts/d3/$tag"
    if ! grep -q '^EXIT 0 ' "$run/status" 2>/dev/null; then
        echo "WAITING_GPU $batch" > "$out/STATUS"
        while :; do
            if processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; then
                break
            fi
            sleep 20
        done
        echo "COLLECTING $batch" > "$out/STATUS"
        MAX_RESPONSE_LENGTH=1024 bash scripts/run_d24_tool_eval.sh "$tag" 42 "" \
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
            "data.val_files=['$out/$file']" \
            "reward.custom_reward_function.path=$root/rewards/r1_collect.py" > "$out/batch-$batch.log" 2>&1
    fi
    "$py" scripts/audit_d24_r1_full_collection.py "$out/$file" "$run" "$prompts" > "$out/batch-$batch.calls.json"
    echo "COLLECTED $batch" > "$out/STATUS"
done < "$out/plan.tsv"
echo COLLECTED_ALL > "$out/STATUS"
