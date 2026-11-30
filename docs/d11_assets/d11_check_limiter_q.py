"""变形题 1 验收：排队超时。用法：python d11_check_limiter_q.py <模块名>
Limiter(max_concurrency, timeout, queue_timeout) ；排队超过 queue_timeout 记 status="rejected"""
import asyncio, importlib, sys, time
Limiter = importlib.import_module(sys.argv[1]).Limiter

async def fake_tool(d, fail=False):
    await asyncio.sleep(d)
    if fail: raise ValueError("tool failed")
    return f"slept {d}"

async def test_reject():
    # 2 个名额，每个任务 0.3s，排队最多 0.4s → 第 1 批(0.0) 第 2 批(0.3) 能进，第 3 批(要等 0.6) 被拒
    lim = Limiter(max_concurrency=2, timeout=1.0, queue_timeout=0.4)
    t0 = time.monotonic()
    async with asyncio.TaskGroup() as tg:
        ts = [tg.create_task(lim.run(f"j{i}", fake_tool, 0.3)) for i in range(6)]
    recs = [t.result() for t in ts]
    for r in recs: print("   ", r)
    st = [r["status"] for r in recs]
    print(f"  wall={time.monotonic()-t0:.2f}s peak={lim.peak} running={lim.running} ok={st.count('ok')} rejected={st.count('rejected')}")
    assert st.count("ok") == 4 and st.count("rejected") == 2, "应 4 个 ok、2 个 rejected"
    assert all(0.38 < r["wait_s"] < 0.45 for r in recs if r["status"] == "rejected"), "rejected 的 wait_s 应约 0.4"
    assert all(r["run_s"] is None for r in recs if r["status"] == "rejected"), "rejected 没执行，run_s 应为 None"
    assert lim.peak == 2 and lim.running == 0
    for _ in range(2): await asyncio.wait_for(lim.sem.acquire(), 0.1)
    print("  test_reject 通过：被拒的任务没占名额，名额全部归还")

async def test_still_ok():
    # queue_timeout=None 时行为与原题一致（排队不限时）
    lim = Limiter(max_concurrency=3, timeout=0.5, queue_timeout=None)
    jobs = [(0.2, False), (0.2, False), (1.0, False), (0.2, True), (0.2, False),
            (0.2, False), (1.0, False), (0.2, False), (0.2, True), (0.2, False)]
    async with asyncio.TaskGroup() as tg:
        ts = [tg.create_task(lim.run(f"j{i}", fake_tool, d, f)) for i, (d, f) in enumerate(jobs)]
    st = [t.result()["status"] for t in ts]
    assert (st.count("ok"), st.count("timeout"), st.count("error")) == (6, 2, 2) and lim.peak == 3
    print("  test_still_ok 通过：原题行为不变")

async def test_cancel_in_queue():
    # 排队中被外部取消：CancelledError 要传出去，不能记成 rejected，名额不能少
    lim = Limiter(max_concurrency=1, timeout=5, queue_timeout=5)
    a = asyncio.create_task(lim.run("holder", fake_tool, 0.5))
    await asyncio.sleep(0.05)
    b = asyncio.create_task(lim.run("waiter", fake_tool, 0.1))
    await asyncio.sleep(0.05); b.cancel()
    try:
        r = await b; raise AssertionError(f"排队中的取消被吞了，返回了 {r}")
    except asyncio.CancelledError:
        pass
    assert (await a)["status"] == "ok"
    assert lim.running == 0
    await asyncio.wait_for(lim.sem.acquire(), 0.1)
    print("  test_cancel_in_queue 通过：排队中的取消已传播，名额完好")

asyncio.run(test_reject()); asyncio.run(test_still_ok()); asyncio.run(test_cancel_in_queue())
