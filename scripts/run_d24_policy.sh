#!/usr/bin/env bash
set -euo pipefail

tag=${1:?Provide a unique D24 tag}
steps=${2:?Provide the step count}
policy=${3:?Provide a failure policy}
rate=${4:?Provide the target create fault rate}
seed=${5:?Provide the paired seed}
train_file=${6:-}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "GPU has an active compute process" >&2
    exit 1
fi

out="$root/artifacts/d3/$tag"
mkdir "$out"
set -a
source "$root/.env.osb"
set +a
export PYTHONPATH="$root"
export VERL_USE_EXTERNAL_MODULES=agentenv_adv.trainer

# 2026-11-25: AGENTENV_TOOL_VARIANT=layer selects the execution-layer arm; unset/direct = the original tool.
variant=${AGENTENV_TOOL_VARIANT:-direct}
"$root/third_party/verl/.venv/bin/python" - "$root" "$out" "$rate" "$seed" "$train_file" "$variant" "$tag" <<'PY'
from pathlib import Path
import os
import sys

import yaml

root, out = map(Path, sys.argv[1:3])
rate, seed = float(sys.argv[3]), int(sys.argv[4])
variant, tag = sys.argv[6], sys.argv[7]
config = yaml.safe_load((root / "configs/tools/opensandbox_code_tool.yaml").read_text())
tool = config["tools"][0]
tool["class_name"] = "agentenv_tools.d24_fault_loop.D24FaultTool"
tool["config"].update(domain=os.environ.get("AGENTENV_OSB_DOMAIN", "127.0.0.1:18091"), log_dir=str(out / "tool_calls"),
                      create_fail_rate=rate, fault_seed=seed, infra_retries=1)
if sys.argv[5] and os.environ.get("AGENTENV_FAULT_FIRST_CREATE_ONLY", "0") != "1":
    tool["config"]["fault_per_create"] = True   # 2026-11-25: =1 keeps the D20 rule (only the first create is eligible)
if variant == "layer":
    tool["class_name"] = "agentenv_tools.d24_fault_loop.D24LayerFaultTool"
    idle = int(os.environ.get("AGENTENV_LAYER_MAX_IDLE", 2))      # per AgentLoopWorker (8 workers)
    tool["config"].update(
        tokens=int(os.environ.get("AGENTENV_LAYER_TOKENS", 8)),     # D16 SSD value
        deadline=float(os.environ.get("AGENTENV_LAYER_DEADLINE", 30)),  # D16 SSD sweep: 30 s -> 0 backpressure
        token_key=f"agentenv:d24:{tag}", max_idle=idle, warmup_concurrency=idle,
        pool_name=f"agentenv-d24-{tag}",
        token_scope=os.environ.get("AGENTENV_LAYER_TOKEN_SCOPE", "create"),        # 2026-11-26
        use_pool=os.environ.get("AGENTENV_LAYER_USE_POOL", "1") == "1",
    )
elif variant == "pool":                                           # PLAN group B: SDK warm pool only
    tool["class_name"] = "agentenv_tools.d24_fault_loop.D24PoolFaultTool"
    idle = int(os.environ.get("AGENTENV_LAYER_MAX_IDLE", 2))
    tool["config"].update(max_idle=idle, warmup_concurrency=idle, pool_name=f"agentenv-d24-{tag}")
elif variant != "direct":
    raise SystemExit(f"unknown AGENTENV_TOOL_VARIANT={variant}")
if os.environ.get("AGENTENV_UNRECOVERABLE", "0") == "1":   # 2026-11-25: end the trajectory on infra failure
    tool["config"]["unrecoverable"] = True
(out / "tool_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
loop = [{"name": "d24_tool_agent", "_target_": "agentenv_tools.d24_fault_loop.D24FaultLoop"}]
(out / "agent_loop.yaml").write_text(yaml.safe_dump(loop, sort_keys=False))
PY

evaluation=()
training_data=()
if [ -n "$train_file" ]; then
    test -s "$train_file"
    training_data=("data.train_files=['$train_file']")
fi
if [ "$steps" -ge 20 ]; then
    evaluation_file="$root/artifacts/d24/gsm8k_eval_128.parquet"
    test -s "$evaluation_file"
    evaluation=(trainer.val_before_train=true trainer.test_freq=20 data.val_max_samples=-1
                "data.val_files=['$evaluation_file']" actor_rollout_ref.rollout.val_kwargs.do_sample=false
                "trainer.validation_data_dir=$out/validation" "trainer.save_freq=$steps")
fi

bash scripts/run_d3.sh "$tag" "$steps" \
    trainer.use_v1=true trainer.v1.trainer_mode=agentenv_sync trainer.resume_mode=disable \
    algorithm.adv_estimator=grpo_valid_only "++algorithm.grpo_failure_policy=$policy" ++algorithm.grpo_min_k=2 \
    "++algorithm.grpo_trace_path=$out/advantages.jsonl" \
    "data.seed=$seed" "actor_rollout_ref.rollout.seed=$seed" "actor_rollout_ref.actor.data_loader_seed=$seed" \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    "actor_rollout_ref.rollout.multi_turn.tool_config_path=$out/tool_config.yaml" \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=3 \
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=$out/agent_loop.yaml" \
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=agentenv_tools.d24_fault_loop.D24AgentLoopManager \
    actor_rollout_ref.rollout.agent.default_agent_loop=d24_tool_agent \
    "trainer.v1.sampler.custom_sampler.path=$root/agentenv_tools/tq_probe_sampler.py" \
    "trainer.v1.sampler.custom_sampler.name=${AGENTENV_SAMPLER:-ToolCallProbeReplayBuffer}" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$root" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=agentenv_adv.trainer \
    "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_TQ_PROBE_OUT=$out/tq_probe.jsonl" \
    '++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_TQ_PROBE_ALL_ROWS="1"' \
    "${training_data[@]}" \
    "${evaluation[@]}" "${@:7}"

read -r marker exit_code _ < "$out/status"
test "$marker" = EXIT
exit "$exit_code"
