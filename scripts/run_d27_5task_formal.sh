#!/usr/bin/env bash
# D27 Highlight-② Formal 3-Policy x 5-Seed Paired Queue on the Frozen 5-Task Code-Tool Benchmark.
#
# Experimental design (strictly pre-registered, zero post-hoc task filtering):
#   - Dataset: frozen `artifacts/d24/d27-5task-data` (5 tasks 1:1:1:1:1 interleaved:
#     `d27_divisor_count`, `d27_conditional_sum` [internal unlearnable control],
#     `d27_rg_number_sorting`, `d27_rg_number_filtering`, `d27_rg_fraction_simplification`).
#   - 3 progressive policies:
#       1) `unmasked`      : native verl GRPO baseline (1st-order + 2nd-order pollution)
#       2) `mask_only`     : zero invalid gradient + aligned loss_mask denominator (fixes 1st-order only)
#       3) `exclude_min_k` : exclude invalid from group mean/std + zero gradient + min_k=2 (fixes both)
#   - 5 paired seeds: 42, 43, 44, 45, 46 (45 steps x 8x8 = 2,880 train trajs/run; no-fault eval at 0/15/30/45).
#   - Two-milestone queue ordering (reusing completed s42 mask_only & exclude_min_k runs):
#       Milestone 1a (~1.0h): `unmasked 42` -> completes all 3 policies on seed 42 immediately.
#       Milestone 1b (+7.9h): counterbalanced `mask_only` & `exclude_min_k` on seeds 43-46 -> completes
#                             5-seed primary paired test (`exclude_min_k` vs `mask_only`) at ~8.9h.
#       Milestone 2  (+3.9h): `unmasked` on seeds 43-46 -> completes full 3x5=15 formal matrix at ~12.8h.
#
# Run in tmux `agentenv-d27-formal` on 406-campus:
#   bash scripts/run_d27_5task_formal.sh
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/d27-5task-probe"
data_dir="$root/artifacts/d24/d27-5task-data"
py="$root/third_party/verl/.venv/bin/python"
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9

PROCESS_REWARD=${AGENTENV_PROCESS_REWARD:-0.5}
FAULT_RATE=${AGENTENV_FAULT_RATE:-0.35}
FAULT_PCT=$("$py" -c "print(int(round(float('$FAULT_RATE') * 100)))")
STEPS=${STEPS:-45}
TEST_FREQ=${TEST_FREQ:-15}

tag=preflight
trap 'printf "FAILED %s line=%s\n" "$tag" "$LINENO" > "$out/STATUS"' ERR
status() { printf '%s\n' "$*" > "$out/STATUS"; echo "$(date +%F' '%T) $*" >> "$out/progress.log"; }
clean() { bash scripts/d13/cleanup.sh ssd > /dev/null 2>&1 || true; }

train="$data_dir/train_5task_600.parquet"
val="$data_dir/test_5task_200.parquet"
model="$root/models/Qwen3-1.7B-70d244cc"
test -s "$train" && test -s "$val"
test -s "$model/model-00001-of-00002.safetensors"

# Verify frozen dataset SHA256 matches seed-42 probe
"$py" - "$data_dir/manifest.json" "$train" "$val" <<'PY'
from hashlib import sha256
import json, pathlib, sys
m = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert sha256(pathlib.Path(sys.argv[2]).read_bytes()).hexdigest() == m["train_sha256"], "train_sha256 mismatch"
assert sha256(pathlib.Path(sys.argv[3]).read_bytes()).hexdigest() == m["test_sha256"], "test_sha256 mismatch"
PY

plan_file="$out/formal_plan.tsv"
cat > "$plan_file" <<'EOF'
mask_only	42
exclude_min_k	42
unmasked	42
exclude_min_k	43
mask_only	43
mask_only	44
exclude_min_k	44
exclude_min_k	45
mask_only	45
mask_only	46
exclude_min_k	46
unmasked	43
unmasked	44
EOF

resolve_anchor_ckpt() {
    local s=$1
    echo "$root/checkpoints/grpo_d3_d27-5task8x8-anchor-s${s}/global_step_0"
}

refresh_summary() {
    PYTHONPATH="$root:$root/scripts" "$py" scripts/summarize_d27_5task.py \
        --root "$root" --out "$out/summary.json" > /dev/null
}

while IFS=$'\t' read -r policy seed; do
    tag="d27-5task8x8-${policy}-u${FAULT_PCT}-p${PROCESS_REWARD}-s${seed}"
    run="$root/artifacts/d3/$tag"
    if [ -s "$out/$tag.audit.json" ]; then
        continue
    fi

    if ! grep -q '^EXIT 0 ' "$run/status" 2>/dev/null; then
        [ -d "$run" ] && mv "$run" "$run.failed-$(date +%s)"
        ckpt=$(resolve_anchor_ckpt "$seed")
        init=(trainer.resume_mode=resume_path "trainer.resume_from_path=$ckpt"
              trainer.del_local_ckpt_after_load=false 'actor_rollout_ref.actor.checkpoint.load_contents=[model]')
        extra=()
        if [ ! -s "$ckpt/actor/model_world_size_1_rank_0.pt" ]; then
            init=(trainer.resume_mode=disable)
            extra=(++trainer.agentenv_save_step_zero=true
                   "trainer.default_local_dir=$root/checkpoints/grpo_d3_d27-5task8x8-anchor-s${seed}")
        fi

        status "WAITING_GPU $tag"
        until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do
            sleep 20
        done
        clean
        status "RUNNING $tag"

        AGENTENV_UNRECOVERABLE=1 AGENTENV_FAULT_FIRST_CREATE_ONLY=1 AGENTENV_TOOL_VARIANT=direct \
        AGENTENV_SAMPLER=FastPollProbeReplayBuffer AGENTENV_PROCESS_REWARD="$PROCESS_REWARD" \
        MAX_RESPONSE_LENGTH=640 \
        bash scripts/run_d24_policy.sh "$tag" "$STEPS" "$policy" "$FAULT_RATE" "$seed" "$train" \
            "actor_rollout_ref.model.path=$model" \
            ++data.apply_chat_template_kwargs.enable_thinking=false \
            data.train_batch_size=8 actor_rollout_ref.actor.ppo_mini_batch_size=8 actor_rollout_ref.rollout.n=8 \
            ++algorithm.grpo_mask_only_zero_loss_mask=true \
            "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_PROCESS_REWARD=\"$PROCESS_REWARD\"" \
            actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
            'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
            actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.use_kl_loss=false \
            actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=true \
            actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=false \
            actor_rollout_ref.rollout.multi_turn.format=hermes actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5 \
            actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
            ++actor_rollout_ref.actor.checkpoint.save_lora_only=true trainer.save_freq=-1 \
            trainer.val_before_train=true "trainer.test_freq=$TEST_FREQ" trainer.total_epochs=1 \
            "data.val_files=['$val']" data.val_max_samples=-1 data.val_batch_size=8 \
            "trainer.validation_data_dir=$run/validation" \
            actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=true \
            actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
            "reward.custom_reward_function.path=$root/rewards/d27_5task_process.py" \
            "${init[@]}" "${extra[@]}" \
            > "$out/$tag.log" 2>&1 || true
        clean
    fi

    status "AUDITING $tag"
    PYTHONPATH="$root" "$py" scripts/audit_d25_layer.py "$run" direct "$STEPS" "$FAULT_PCT" "$out/$tag.log" > "$out/$tag.audit.json.tmp"
    mv "$out/$tag.audit.json.tmp" "$out/$tag.audit.json"
    refresh_summary
done < "$plan_file"

refresh_summary
status "DONE"
