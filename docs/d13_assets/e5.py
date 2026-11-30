import asyncio, time
t0 = time.monotonic()
def log(m): print(f"[{time.monotonic()-t0:.2f}s] {m}")

_cleanups = set()          # 持有所有清理任务的强引用

async def run_cleanup(coro):
    t = asyncio.create_task(coro)
    _cleanups.add(t)
    t.add_done_callback(_cleanups.discard)
    await asyncio.shield(t)   # 外层被取消也只是不再等，t 继续跑

async def drain_cleanups():
    if _cleanups:
        log(f"退出前等 {len(_cleanups)} 个清理任务")
        await asyncio.gather(*_cleanups, return_exceptions=True)

async def destroy(name):
    log(f"{name} destroy 开始")
    await asyncio.sleep(0.5)
    log(f"{name} destroy 完成")

async def release_token(name):
    await asyncio.sleep(0.05)
    log(f"{name} 令牌归还")

class Sandbox:
    def __init__(self, name): self.name = name
    async def __aenter__(self):
        log(f"{self.name} create"); return self
    async def __aexit__(self, *exc):
        await run_cleanup(destroy(self.name))

async def traj(name):
    log(f"{name} 拿令牌")
    try:
        async with Sandbox(name):
            await asyncio.sleep(10)
    finally:
        await run_cleanup(release_token(name))

async def main():
    t = asyncio.create_task(traj("A"))
    await asyncio.sleep(0.2)
    t.cancel(); await asyncio.sleep(0.1); t.cancel()
    try: await t
    except asyncio.CancelledError: log("A 被取消了")
    await drain_cleanups()
    log("main 结束")
asyncio.run(main())
