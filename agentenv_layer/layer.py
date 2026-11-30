"""
C 组：B 组（SandboxPoolAsync 预热池）+ AgentEnv 执行层（D14）。
接口和 A/B 组一样：create / execute / release；负载器调用的是 make_c_tool 返回的 call。
需要用 verl 的 venv 运行，PYTHONPATH=~/AgentEnv。
"""

from agentenv_bench.tool_a import SCHEMA
from agentenv_bench.tool_b import PoolCodeTool
from agentenv_tools.opensandbox_code_tool import OpenSandboxCodeTool
from agentenv_layer.tokens import GlobalTokens

import os
import time
from uuid import uuid4
import redis.asyncio as redis
import contextvars
import asyncio
import random

_DEADLINE = contextvars.ContextVar("agentenv_c_deadline", default=None)
BACKPRESSURE_TEXT = "执行环境繁忙，本次代码没有执行"

class Backpressure(Exception):
    """截止时间内没拿到令牌"""


#先沿用b组工具
class LayerCodeTool(PoolCodeTool):
    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        limit = int(config.get("tokens", 0))
        self.tokens = None
        if limit > 0:
            r = redis.from_url(config.get("redis_url", "redis://127.0.0.1:6390/0"))
            key = config.get("token_key", "agentenv:c:create")
            self.tokens = GlobalTokens(r, key, limit, lease_s=30.0)
        d = float(config.get("deadline", 0))
        self.deadline_s = d if d > 0 else None

        self.backoff_base = float(config.get("backoff_base", 0.2))
        self.backoff_cap = float(config.get("backoff_cap", 2.0))
        # 2026-11-26: token_scope="create" (default, D14 behaviour) guards only sandbox creation;
        # "all" holds one token from create through the run (endpoint lookup + execd) and takes one for the delete,
        # so every server request a call makes goes through the global limit. use_pool=False skips the SDK pool.
        self.token_scope = config.get("token_scope", "create")
        if self.token_scope not in ("create", "all"):
            raise ValueError(f"unknown token_scope {self.token_scope}")
        self.use_pool = bool(config.get("use_pool", True))


    async def execute(self, instance_id, parameters, **kwargs):
        if self.deadline_s is None:
            return await super().execute(instance_id, parameters, **kwargs)
        tok = _DEADLINE.set(time.monotonic() + self.deadline_s)
        try:
            return await super().execute(instance_id, parameters, **kwargs)
        finally:
            _DEADLINE.reset(tok)

    async def _attempt(self, st, code, record):
        if record.get("retried"):
            await self._backoff(record)
        if self.tokens is not None and self.token_scope == "all":
            return await self._attempt_with_token(st, code, record)
        text = await super()._attempt(st, code, record)
        #查看是否有背压标记，有则取出并删除
        if record.pop("_backpressure", False):
            record.update(status="backpressure", error=f"no token within {self.deadline_s}s")
            return BACKPRESSURE_TEXT
        return text

    async def _attempt_with_token(self, st, code, record):
        """token_scope="all": one token covers create + endpoint lookup + run of this attempt."""
        deadline = _DEADLINE.get()
        timeout = None if deadline is None else deadline - time.monotonic()
        holder = f"{os.getpid()}-{uuid4().hex}"
        t0 = time.monotonic()
        if timeout is not None and timeout <= 0:
            record.update(status="backpressure", error="deadline already passed")
            return BACKPRESSURE_TEXT
        got = False
        try:
            async with self.tokens.slot(holder, timeout=timeout):
                got = True
                record["token_wait_s"] = round(record.get("token_wait_s", 0) + time.monotonic() - t0, 3)
                return await PoolCodeTool._attempt(self, st, code, record)   # skip LayerCodeTool's own wrapper
        except TimeoutError:
            if got:
                raise
            record["token_wait_s"] = round(record.get("token_wait_s", 0) + time.monotonic() - t0, 3)
            record.update(status="backpressure", error=f"no token within {self.deadline_s}s")
            return BACKPRESSURE_TEXT

    async def _destroy(self, st):
        """token_scope="all": the delete request also takes a token; after 30 s without one, delete anyway so
        sandboxes never leak."""
        if self.tokens is None or self.token_scope != "all" or st.get("sandbox") is None:
            return await super()._destroy(st)
        holder = f"{os.getpid()}-{uuid4().hex}"
        try:
            async with self.tokens.slot(holder, timeout=30.0):
                return await super()._destroy(st)
        except TimeoutError:
            if st.get("sandbox") is None:      # the delete itself ran and timed out inside the slot
                raise
            return await super()._destroy(st)

    async def _backoff(self, record):
        n = 1
        #full jitter
        wait = random.uniform(0, min(self.backoff_cap, self.backoff_base * 2 ** n))
        deadline = _DEADLINE.get()
        if deadline is not None:
            wait = min(wait, max(0.0, deadline - time.monotonic()))
        record["backoff_s"] = round(wait, 3)
        await asyncio.sleep(wait)

    async def _new_sandbox(self):
        if not self.use_pool:                   # 2026-11-26: create directly, like the A arm
            return await OpenSandboxCodeTool._new_sandbox(self)
        if self.tokens is None or self.token_scope == "all":   # "all": the token is already held by _attempt
            return await super()._new_sandbox()
        rec = self._cur_record.get()
        #取出截止时刻
        deadline = _DEADLINE.get()
        timeout = None if deadline is None else deadline - time.monotonic()

        #这里主要是防止重试的时候就已经没有时间预算了，这样也就不用再去申请令牌了
        if timeout is not None and timeout <= 0:
            if rec is not None:
                rec["_backpressure"] = True
            raise Backpressure("deadline already passed")
        

        holder = f"{os.getpid()}-{uuid4().hex}"
        t0 = time.monotonic()
        got = False

        try:
            async with self.tokens.slot(holder, timeout=timeout):
                #这里如果排队超时，则不会进入到slot的yield，也就不会往下执行got=true
                got = True
                wait = time.monotonic() - t0
        
                if rec is not None:
                    rec["token_wait_s"] = round(rec.get("token_wait_s", 0) + wait, 3)
                return await super()._new_sandbox()
        except TimeoutError:
            if got:
                raise
            if rec is not None:
                rec["_backpressure"] = True
                rec["token_wait_s"] = round(rec.get("token_wait_s", 0) + time.monotonic() - t0, 3)
            raise Backpressure(f"no token within {timeout:.2f}s") from None
            
        
    async def close(self):
        released = await super().close()
        if self.tokens is not None:
            await self.tokens.r.aclose()
        return released

def make_c_tool(domain, max_idle=8, grace="50ms", timeout=5.0, resource=None, **extra):
    tool = LayerCodeTool({"domain": domain, "timeout": timeout, "sandbox_ttl": 300,
                          "max_idle": max_idle, "pool_name": "agentenv-c",
                          "sandbox_env": {"EXECD_API_GRACE_SHUTDOWN": grace},
                          "resource": resource, **extra}, SCHEMA)
    async def call(traj_id, turn, code, fault):
        iid, _ = await tool.create()
        try:
            _, _, rec = await tool.execute(iid, {"code": code})
        finally:
            await tool.release(iid)
        return dict(rec)

    call.tool = tool
    return call