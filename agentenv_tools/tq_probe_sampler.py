import json
import os

import transfer_queue as tq
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer

OUT = os.environ.get("AGENTENV_TQ_PROBE_OUT", "/home/zcj/AgentEnv/artifacts/d6/tq_probe.jsonl")


class ToolCallProbeReplayBuffer(ReplayBuffer):
    """采样逻辑照旧；采完后从 TQ 读回这批轨迹的 extra_fields，把 agentenv_tool_calls 写进文件。"""

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                               select_fields=["extra_fields"])
        n_traj = n_calls = 0
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "a") as f:
            for key, value in zip(batch.keys, data["extra_fields"]):
                ef = getattr(value, "data", value)
                calls = ef.get("agentenv_tool_calls", []) if isinstance(ef, dict) else []
                n_traj += 1
                n_calls += len(calls)
                if calls or os.environ.get("AGENTENV_TQ_PROBE_ALL_ROWS") == "1":
                    row = {"step": global_steps, "partition": partition_id, "key": key, "calls": calls}
                    if isinstance(ef, dict) and "d24_fault_assignment" in ef:
                        row["fault_assignment"] = ef["d24_fault_assignment"]
                    f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        print(f"[tq_probe] step={global_steps} 轨迹={n_traj} 工具调用={n_calls}", flush=True)
        return batch, metrics


class FastPollProbeReplayBuffer(ToolCallProbeReplayBuffer):
    """2026-11-25, execution-layer arms only: same probe, but poll every 0.05 s instead of the 2.0 s default
    (replay_buffer.py:144/409), so timing_s/gen is not quantized to 2 s. Every other constructor argument is passed
    through untouched, exactly as verl gives it to a custom sampler (trainer_base.py:156-163)."""

    def __init__(self, sampler_kwargs, **kwargs):
        interval = float((sampler_kwargs or {}).get("poll_interval", 0.05))
        super().__init__(sampler_kwargs=sampler_kwargs, poll_interval=interval, **kwargs)
