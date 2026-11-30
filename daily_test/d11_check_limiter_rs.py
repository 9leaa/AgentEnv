"""变形题 3 验收：运行中动态调整并发上限。用法：python d11_check_limiter_rs.py <模块名>
要求：Limiter 有 resize(n)；self.sem 换成自己写的、能改上限的信号量（保留 acquire()/release() 接口）"""
import asyncio, importlib, sys, time
Limiter = importlib.import_module(sys.argv[1]).Limiter

async def fake_tool(d):
    await asyncio.sleep(d); return f"slept {d}"

async def sample_peak(lim, start, end, out):
    """在 [start, end] 时间段里每 20 ms 采样一次 running，记录最大值"""
    t0 = time.monotonic()
    await asyncio.sleep(start)
    while time.monotonic() - t0 < end:
        out.append(lim.running); await asyncio.sleep(0.02)

async def test_grow():
    # 上限 1 → 0.1 s 时调到 3：排队的任务应当立刻被放进去，不用等别人 release
    lim = Limiter(max_concurrency=1, timeout=5)
    t0 = time.monotonic()
    asyncio.get_running_loop().call_later(0.1, lim.resize, 3)
    async with asyncio.TaskGroup() as tg:
        ts = [tg.create_task(lim.run(f"g{i}", fake_tool, 0.3)) for i in range(6)]
    wall = time.monotonic() - t0
    recs = [t.result() for t in ts]
    print("    wait_s:", [r["wait_s"] for r in recs], f"wall={wall:.2f}s peak={lim.peak}")
    assert all(r["status"] == "ok" for r in recs)
    assert lim.peak == 3, f"调大后峰值应为 3，实际 {lim.peak}"
    assert 0.08 < recs[1]["wait_s"] < 0.15, "调大的那一刻，排队的 g1 应该马上进去（wait_s≈0.1）"
    assert wall < 0.8, f"wall 应约 0.7 s，实际 {wall:.2f}（调大后没唤醒排队的任务？）"
    print("  test_grow 通过")

async def test_shrink():
    # 上限 3 → 0.1 s 时调到 1：已经在跑的 3 个不受影响，之后最多同时 1 个
    lim = Limiter(max_concurrency=3, timeout=5)
    t0 = time.monotonic()
    asyncio.get_running_loop().call_later(0.1, lim.resize, 1)
    samples = []
    async with asyncio.TaskGroup() as tg:
        tg.create_task(sample_peak(lim, 0.35, 1.1, samples))
        ts = [tg.create_task(lim.run(f"s{i}", fake_tool, 0.3)) for i in range(6)]
    wall = time.monotonic() - t0
    recs = [t.result() for t in ts]
    print("    wait_s:", [r["wait_s"] for r in recs], f"wall={wall:.2f}s 调小后最大并发={max(samples)}")
    assert all(r["status"] == "ok" for r in recs), "调小不应该砍掉正在跑的任务"
    assert max(samples) <= 1, "调小到 1 之后，同时运行的不能超过 1 个"
    assert 1.1 < wall < 1.35, f"wall 应约 1.2 s，实际 {wall:.2f}"
    print("  test_shrink 通过")

async def test_slots_back():
    # 调整过上限之后，名额计数仍然正确：跑完一批，再按新上限能拿满、不能多拿
    lim = Limiter(max_concurrency=2, timeout=5)
    lim.resize(4)
    async with asyncio.TaskGroup() as tg:
        for i in range(8): tg.create_task(lim.run(f"b{i}", fake_tool, 0.05))
    assert lim.running == 0 and lim.peak == 4
    for _ in range(4): await asyncio.wait_for(lim.sem.acquire(), 0.1)
    try:
        await asyncio.wait_for(lim.sem.acquire(), 0.1); raise AssertionError("拿到了第 5 个名额，计数错了")
    except TimeoutError:
        pass
    print("  test_slots_back 通过")

async def main():
    await test_grow(); await test_shrink(); await test_slots_back()
asyncio.run(main())
