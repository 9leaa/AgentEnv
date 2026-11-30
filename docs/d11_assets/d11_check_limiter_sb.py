"""变形题 2 验收：清理被二次取消也不能漏沙箱。
用法：python d11_check_limiter_sb.py <模块名>
模块里要有：Limiter（第 1 题那版）和 async def use_sandbox(pool, d)"""
import asyncio, importlib, sys, time
mod = importlib.import_module(sys.argv[1])
Limiter, use_sandbox = mod.Limiter, mod.use_sandbox

class FakePool:
    """假沙箱池：acquire 要 0.1 s（建沙箱），release 要 0.3 s（删沙箱）。live 里是还没删掉的沙箱"""
    def __init__(self):
        self.live, self.n = set(), 0
    async def acquire(self):
        await asyncio.sleep(0.1)
        self.n += 1; sb = f"sb{self.n}"; self.live.add(sb)
        return sb
    async def release(self, sb):
        await asyncio.sleep(0.3)
        self.live.discard(sb)

async def test_normal():
    pool = FakePool()
    r = await use_sandbox(pool, 0.1)
    assert pool.live == set(), f"正常结束后沙箱没删：{pool.live}"
    print("  test_normal 通过：返回", repr(r))

async def test_timeout_in_limiter():
    pool = FakePool()
    lim = Limiter(max_concurrency=2, timeout=0.3)
    async with asyncio.TaskGroup() as tg:
        ts = [tg.create_task(lim.run(f"j{i}", use_sandbox, pool, 1.0)) for i in range(4)]
    st = [t.result()["status"] for t in ts]
    await asyncio.sleep(0.5)
    assert st == ["timeout"] * 4, st
    assert pool.live == set(), f"超时后沙箱没删：{pool.live}"
    print("  test_timeout_in_limiter 通过：4 个超时，沙箱全删")

async def test_double_cancel():
    pool = FakePool()
    t = asyncio.create_task(use_sandbox(pool, 1.0))
    await asyncio.sleep(0.2); t.cancel()        # 第 1 次取消：此时在执行（sleep）
    await asyncio.sleep(0.1); t.cancel()        # 第 2 次取消：此时正在删沙箱（release 要 0.3 s）
    try:
        await t; raise AssertionError("取消没有传播出来")
    except asyncio.CancelledError:
        pass
    await asyncio.sleep(0.5)                    # 给后台清理留时间
    assert pool.live == set(), f"二次取消后沙箱漏了：{pool.live}"
    print("  test_double_cancel 通过：二次取消后沙箱仍然删掉，取消照常传播")

async def main():
    await test_normal(); await test_timeout_in_limiter(); await test_double_cancel()
asyncio.run(main())
