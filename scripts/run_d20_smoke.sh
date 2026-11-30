#!/usr/bin/env bash
set -euo pipefail

mode=${1:?Usage: bash scripts/run_d20_smoke.sh baseline|fault TAG}
tag=${2:?Provide a unique run tag}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d3/$tag"
mkdir "$out"

set -a
source "$root/.env.osb"
set +a
export PYTHONPATH="$root"
export VERL_USE_EXTERNAL_MODULES=agentenv_adv.trainer
export AGENTENV_TQ_PROBE_OUT="$out/tq_probe.jsonl" AGENTENV_TQ_PROBE_ALL_ROWS=1

case "$mode" in
    baseline) rate=0; policy=mask_only; compare=true ;;
    fault) rate=0.25; policy=exclude_min_k; compare=false ;;
    *) echo "Expected baseline or fault" >&2; exit 2 ;;
esac

"$root/third_party/verl/.venv/bin/python" - "$root" "$out" "$rate" <<'PY'
import sys
from pathlib import Path

import yaml

root, out, rate = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
config = yaml.safe_load((root / "configs/tools/opensandbox_code_tool.yaml").read_text())
tool = config["tools"][0]
tool["class_name"] = "agentenv_tools.d20_fault_tool.D20FaultTool"
tool["config"].update(domain="127.0.0.1:18091", log_dir=str(out / "tool_calls"),
                      create_fail_rate=rate, create_fail_attempts=2, infra_retries=1)
(out / "tool_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY

if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "GPU has an active compute process" >&2
    exit 1
fi

bash scripts/run_d3.sh "$tag" 2 \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=agentenv_sync \
    algorithm.adv_estimator=grpo_valid_only \
    "++algorithm.grpo_failure_policy=$policy" \
    ++algorithm.grpo_min_k=2 \
    "++algorithm.grpo_verify_reference=$compare" \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    "actor_rollout_ref.rollout.multi_turn.tool_config_path=$out/tool_config.yaml" \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=3 \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    "trainer.v1.sampler.custom_sampler.path=$root/agentenv_tools/tq_probe_sampler.py" \
    trainer.v1.sampler.custom_sampler.name=ToolCallProbeReplayBuffer \
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$root" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=agentenv_adv.trainer \
    "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_TQ_PROBE_OUT=$AGENTENV_TQ_PROBE_OUT" \
    '++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_TQ_PROBE_ALL_ROWS="1"'

read -r marker exit_code _ < "$out/status"
test "$marker" = EXIT
exit "$exit_code"
