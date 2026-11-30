"""限流器验收脚本：python check_limiter.py <模块名>，模块里要有 Limiter 类"""
import asyncio, importlib, sys, time
Limiter = importlib.import_module(sys.argv[1]).Limiter

async def fake_tool(d, fail=False):
    await asyncio.sleep(d)
    if fail: raise ValueError("tool failed")
    return f"slept {d}"

JOBS = [(0.2, False), (0.2, False), (1.0, False), (0.2, True), (0.2, False),
        (0.2, False), (1.0, False), (0.2, False), (0.2, True), (0.2, False)]

async def test_basic():
    lim = Limiter(max_concurrency=3, timeout=0.5)
    t0 = time.monotonic()
    async with asyncio.TaskGroup() as tg:
        ts = [tg.create_task(lim.run(f"j{i}", fake_tool, d, f)) for i, (d, f) in enumerate(JOBS)]
    wall = time.monotonic() - t0
    recs = [t.result() for t in ts]
    for r in recs: print("   ", r)
    st = [r["status"] for r in recs]
    print(f"  wall={wall:.2f}s peak={lim.peak} ok={st.count('ok')} timeout={st.count('timeout')} error={st.count('error')}")
    assert lim.peak == 3, "并发峰值应为 3"
    assert st.count("timeout") == 2 and st.count("error") == 2 and st.count("ok") == 6
    assert all(r["run_s"] < 0.6 for r in recs), "超时任务的 run_s 应约 0.5"
    assert max(r["wait_s"] for r in recs) > 0.3, "后面的任务应该有排队时间"
    print("  test_basic 通过")

async def test_cancel():
    lim = Limiter(max_concurrency=3, timeout=5)
    async def batch():
        async with asyncio.TaskGroup() as tg:
            for i in range(10): tg.create_task(lim.run(f"c{i}", fake_tool, 1.0))
    t = asyncio.create_task(batch()); await asyncio.sleep(0.3); t.cancel()
    try:
        await t; raise AssertionError("外部取消没有传播出来（被吞了？）")
    except asyncio.CancelledError:
        pass
    one = asyncio.create_task(lim.run("single", fake_tool, 1.0)); await asyncio.sleep(0.1); one.cancel()
    try:
        r = await one; raise AssertionError(f"run() 把 CancelledError 吞了，返回了 {r}")
    except asyncio.CancelledError:
        assert one.cancelled()
    assert lim.running == 0, f"取消后 running 应为 0，实际 {lim.running}"
    for _ in range(3): await asyncio.wait_for(lim.sem.acquire(), 0.1)   # 3 个名额都还回来了才能拿到
    print("  test_cancel 通过：取消已传播，名额全部归还")

asyncio.run(test_basic()); asyncio.run(test_cancel())
