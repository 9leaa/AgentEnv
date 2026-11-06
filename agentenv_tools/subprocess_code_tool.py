import asyncio
import json
import os
import time
from uuid import uuid4

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse

from agentenv_tools.executor import INFRA_TEXT, kill_session, run_code, scan_session

BAD_ARGS_TEXT = '参数错误：需要 {"code": "<python 代码>"}'
RECORD_KEYS = ("status", "exit_code", "error", "queue_s", "spawn_s", "exec_s", "retried")


class SubprocessCodeTool(BaseTool):
    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        self.timeout = float(config.get("timeout", 2.0))
        self.max_output_chars = int(config.get("max_output_chars", 4000))
        self.sem = asyncio.Semaphore(int(config.get("concurrency", 16)))
        self.log_dir = config.get("log_dir")       # 建议在 yaml 里写绝对路径；不配就不写 jsonl
        self._inst = {}                            # instance_id → 这次调用的状态

    async def create(self, instance_id=None, **kwargs):
        iid = instance_id or str(uuid4())          # verl 不传 id，我们自己生成
        self._inst[iid] = {"t_create": time.monotonic(), "sid": None, "record": None}
        return iid, ToolResponse()

    async def execute(self, instance_id, parameters, **kwargs):
        st = self._inst.setdefault(instance_id, {"sid": None, "record": None})
        agent_data = kwargs.get("agent_data")
        record = {"traj_request_id": getattr(agent_data, "request_id", None),
                  "instance_id": instance_id}
        try:
            code = parameters.get("code") if isinstance(parameters, dict) else None
            if not isinstance(code, str):          # 参数不是 dict，或者没有字符串类型的 code
                record.update(status="bad_args", exit_code=None, error="bad parameters",
                              queue_s=0.0, spawn_s=None, exec_s=0.0, retried=False)
                text = BAD_ARGS_TEXT
            else:
                rec = await run_code(code, sem=self.sem, timeout=self.timeout,
                                     max_output_chars=self.max_output_chars)
                st["sid"] = rec["sid"]
                record.update({k: rec.get(k) for k in RECORD_KEYS})
                text = rec["text"]
        except Exception as e:                     # 兜底：自己归为 infra_error，不交给 verl 的通用报错
            record.update(status="infra_error", error=f"tool: {e!r}")
            text = INFRA_TEXT

        st["record"] = record
        if agent_data is not None:                 # 单测里可能没有 agent_data
            agent_data.extra_fields.setdefault("agentenv_tool_calls", []).append(record)
        return ToolResponse(text=text), 0.0, record

    async def release(self, instance_id, **kwargs):
        st = self._inst.pop(instance_id, None)
        if st is None:
            return
        record = st["record"]
        if st["sid"] is not None:
            kill_session(st["sid"])                # 无条件杀一次
            await asyncio.sleep(0.05)
            procs = scan_session(st["sid"])
        else:
            procs = []                             # bad_args 之类：根本没起进程
        if record is not None:
            if procs is None:                      # 没有 /proc（Mac）
                record.update(leftover=None, leftover_check="skipped")
            else:
                record["leftover"] = sum(1 for _, s in procs if s != "Z")   # 僵尸不算
            self._write_jsonl(record)

    def _write_jsonl(self, record):
        if not self.log_dir:
            return
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, f"calls-{os.getpid()}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")