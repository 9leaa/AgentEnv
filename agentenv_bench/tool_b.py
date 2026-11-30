"""B 组：A 组 + OpenSandbox SDK 自带的 SandboxPoolAsync 预热池（D13）。
- 和 A 组共用 D10 的 OpenSandboxCodeTool（同样的错误分类、infra 重试 1 次、字段），只把「建沙箱」换成 pool.acquire。
- 池里的沙箱是一次性的：acquire 出来以后归调用方，用完照样 destroy；池子在后台按 max_idle 补货。
- 调用接口和 A 组一样：async def call(traj_id, turn, code, fault) -> record。
  多了 start()（预热，耗时单独报告，不算进墙钟）和 close()（收尾）。
需要用 verl 的 venv 运行（third_party/verl/.venv），PYTHONPATH=~/AgentEnv。"""
import asyncio
import contextvars
import time
from datetime import timedelta

from opensandbox import AcquirePolicy, InMemoryAsyncPoolStateStore, PoolCreationSpec, SandboxPoolAsync

from agentenv_bench.tool_a import SCHEMA
from agentenv_tools.opensandbox_code_tool import OpenSandboxCodeTool

# acquire 时池子空了会走 _direct_create（现建一个）。用 ContextVar 记下这件事：
# _direct_create 是在调用方自己的 task 里被 await 的，所以里面 set 的值调用方回来能读到。
_DIRECT = contextvars.ContextVar("agentenv_direct_create", default=None)


class _CountingPool(SandboxPoolAsync):
    """只为了打点：区分「从池里取到」和「池空现建」。依赖 SDK 1.2.0 的私有方法 _direct_create。"""
    async def _direct_create(self, *args, **kwargs):
        box = _DIRECT.get()
        if box is not None:
            box["direct"] = True
        return await super()._direct_create(*args, **kwargs)


class PoolCodeTool(OpenSandboxCodeTool):
    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        self.max_idle = int(config.get("max_idle", 8))
        self.pool = _CountingPool(
            pool_name=config.get("pool_name", "agentenv-b"),
            owner_id="agentenv-bench",
            max_idle=self.max_idle,
            state_store=InMemoryAsyncPoolStateStore(),
            connection_config=self.conn,
            creation_spec=PoolCreationSpec(image=self.image, env=self.sandbox_env or None,
                                           metadata={"owner": "agentenv"}, resource=self.resource),
            # 池里沙箱的存活时间：SDK 默认 24 h，太长，进程崩了会留很久，改成和 A 组一样的 sandbox_ttl
            idle_timeout=timedelta(seconds=self.sandbox_ttl),
            warmup_concurrency=int(config.get("warmup_concurrency", 128)),   # SDK 默认值，显式写出来
        )

    async def _new_sandbox(self):
        box = {"direct": False}
        tok = _DIRECT.set(box)
        try:
            sb = await self.pool.acquire(sandbox_timeout=timedelta(seconds=self.sandbox_ttl),
                                         policy=AcquirePolicy.DIRECT_CREATE)   # 池空就现建，和 A 一样能用
        finally:
            _DIRECT.reset(tok)
        rec = self._cur_record.get()
        if rec is not None:
            rec["from_pool"] = not box["direct"]
        return sb

    async def _attempt(self, st, code, record):
        tok = self._cur_record.set(record)
        try:
            return await super()._attempt(st, code, record)
        finally:
            self._cur_record.reset(tok)

    _cur_record = contextvars.ContextVar("agentenv_b_record", default=None)

    async def start(self, wait_full=True, limit_s=300):
        """启动池子并等它补满，返回预热耗时（秒）"""
        t0 = time.monotonic()
        await self.pool.start()
        while wait_full:
            snap = await self.pool.snapshot()
            if snap.idle_count >= self.max_idle:
                break
            if time.monotonic() - t0 > limit_s:
                raise TimeoutError(f"预热超时：idle={snap.idle_count}, last_error={snap.last_error}")
            await asyncio.sleep(0.2)
        return round(time.monotonic() - t0, 3)

    async def close(self):
        """D9 的坑：必须先 shutdown(graceful=False) 停掉后台补货，再 release_all_idle，否则会一直循环"""
        await self.pool.shutdown(graceful=False)
        return await asyncio.wait_for(self.pool.release_all_idle(), timeout=120)


def make_b_tool(domain, max_idle=8, grace="50ms", timeout=5.0, resource=None, **extra):
    tool = PoolCodeTool({"domain": domain, "timeout": timeout, "sandbox_ttl": 300, "max_idle": max_idle,
                         "sandbox_env": {"EXECD_API_GRACE_SHUTDOWN": grace}, "resource": resource, **extra}, SCHEMA)

    async def call(traj_id, turn, code, fault):
        iid, _ = await tool.create()
        try:
            _, _, rec = await tool.execute(iid, {"code": code})
        finally:
            await tool.release(iid)                 # 用过的沙箱直接 destroy，不放回池子
        return dict(rec)

    call.tool = tool                                # run_bench 用它做 start / close
    return call
