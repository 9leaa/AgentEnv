import json
import os

import transfer_queue as tq
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer

OUT = "/home/zcj/AgentEnv/artifacts/d6/tq_probe.jsonl"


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
                if calls:
                    f.write(json.dumps({"step": global_steps, "key": key, "calls": calls},
                                       ensure_ascii=False, default=str) + "\n")
        print(f"[tq_probe] step={global_steps} 轨迹={n_traj} 工具调用={n_calls}", flush=True)
        return batch, metrics