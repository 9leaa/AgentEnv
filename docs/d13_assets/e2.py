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
        await destroy(name)

async def main():
    t = asyncio.create_task(traj("A"))
    await asyncio.sleep(0.2)
    t.cancel()            # 第一次取消：进入 finally
    await asyncio.sleep(0.1)
    t.cancel()            # 第二次取消：打断 finally 里的 await
    try:
        await t
    except asyncio.CancelledError:
        log("A 被取消了")
    await asyncio.sleep(1)
    log("main 结束")
asyncio.run(main())
