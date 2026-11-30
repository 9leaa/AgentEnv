import asyncio, contextvars, time
_DEADLINE = contextvars.ContextVar("d", default=None)
sem = asyncio.Semaphore(1)            # 玩具令牌：只有 1 个

async def new_sandbox(name):          # 很深的一层，参数里没有截止时间
    left = _DEADLINE.get() - time.monotonic()
    print(f"{name}: 剩余预算 {left:.2f}s，开始排队")
    try:
        await asyncio.wait_for(sem.acquire(), timeout=left)
    except TimeoutError:
        return "backpressure"
    try:
        await asyncio.sleep(3)        # 假装 create 要 3 秒
        return "ok"
    finally:
        sem.release()

async def execute(name, budget):      # 最外层：定截止时刻
    _DEADLINE.set(time.monotonic() + budget)
    t0 = time.monotonic()
    st = await new_sandbox(name)
    print(f"{name}: {st}，用时 {time.monotonic()-t0:.2f}s")

async def main():
    async with asyncio.TaskGroup() as g:
        g.create_task(execute("调用1", 5))
        g.create_task(execute("调用2", 1))   # 令牌被调用1占着 3s，自己只等 1s
asyncio.run(main())
