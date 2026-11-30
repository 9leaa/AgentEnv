import asyncio, time
t0 = time.monotonic()
def log(m): print(f"[{time.monotonic()-t0:.2f}s] {m}")

async def destroy(name):
    log(f"{name} destroy 开始")
    await asyncio.sleep(0.5)
    log(f"{name} destroy 完成")

async def traj(name):
    log(f"{name} create")
    try:
        await asyncio.sleep(10)
    finally:
        try:
            await asyncio.shield(destroy(name))
            log(f"{name} shield 之后这一行")
        except asyncio.CancelledError:
            log(f"{name} 外层还是收到了 CancelledError")
            raise

async def main():
    t = asyncio.create_task(traj("A"))
    await asyncio.sleep(0.2)
    t.cancel()
    await asyncio.sleep(0.1)
    t.cancel()
    try:
        await t
    except asyncio.CancelledError:
        log("A 被取消了")
    await asyncio.sleep(1)
    log("main 结束")
asyncio.run(main())
