import asyncio, time, statistics

async def call(sem, work_s, wait_budget):
    t0 = time.monotonic()
    try:
        if wait_budget is None:
            await sem.acquire()                                   # 无限等
        elif wait_budget == 0:
            if sem.locked(): return "backpressure", time.monotonic() - t0
            await sem.acquire()                                   # 立刻拒
        else:
            await asyncio.wait_for(sem.acquire(), wait_budget)    # 等到截止
    except asyncio.TimeoutError:
        return "backpressure", time.monotonic() - t0
    try:
        await asyncio.sleep(work_s)
        return "ok", time.monotonic() - t0
    finally:
        sem.release()

async def scenario(name, n, tokens, work_s, budget):
    sem = asyncio.Semaphore(tokens)
    t0 = time.monotonic()
    res = await asyncio.gather(*(call(sem, work_s, budget) for _ in range(n)))
    ok = [d for s, d in res if s == "ok"]
    bp = sum(1 for s, _ in res if s == "backpressure")
    lat = sorted(d for _, d in res)
    print(f"{name:28s} ok={len(ok):2d} backpressure={bp:2d}  最慢一条 {lat[-1]:.1f}s  整批 {time.monotonic()-t0:.1f}s")

async def main():
    print("短时突发：20 个调用同时到，令牌 8 个，每个干 1s")
    for name, b in [("立刻拒（不等）", 0), ("等到截止 1.5s", 1.5), ("等到截止 3.5s", 3.5), ("无限等", None)]:
        await scenario(name, 20, 8, 1.0, b)
    print("持续过载：80 个调用同时到，令牌 8 个，每个干 1s")
    for name, b in [("立刻拒（不等）", 0), ("等到截止 3.5s", 3.5), ("无限等", None)]:
        await scenario(name, 80, 8, 1.0, b)
asyncio.run(main())
