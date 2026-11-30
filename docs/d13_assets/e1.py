import asyncio, time
t0 = time.monotonic()
def log(m): print(f"[{time.monotonic()-t0:.2f}s] {m}")

async def destroy(name):
    log(f"{name} destroy 开始")
    await asyncio.sleep(0.5)   # 假装调 server DELETE
    log(f"{name} destroy 完成")

async def traj(name):
    log(f"{name} create")
    try:
        await asyncio.sleep(10)   # 假装 run 很久
    finally:
        await destroy(name)

async def main():
    t = asyncio.create_task(traj("A"))
    await asyncio.sleep(0.2)
    t.cancel()
    try:
        await t
    except asyncio.CancelledError:
        log("A 被取消了")
asyncio.run(main())
