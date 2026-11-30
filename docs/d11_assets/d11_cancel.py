import asyncio
import sys
import time

T0 = time.monotonic()
def log(*a):
    print(f"[{time.monotonic() - T0:4.1f}s]", *a)

async def worker(swallow):
    try:
        log("worker: 开始干活")
        await asyncio.sleep(10)
        log("worker: 干完了")
    except asyncio.CancelledError:
        log("worker: 收到 CancelledError")
        if not swallow:
            raise
        log("worker: 把取消吞掉了，假装正常结束")
    finally:
        log("worker: finally 开始清理（模拟 destroy 沙箱 1 s）")
        await asyncio.sleep(1)
        log("worker: finally 清理完")
    return "worker 的返回值"

async def case1():
    """正常取消：cancel → CancelledError 在 await 处抛出 → finally → 调用方 await 也收到 CancelledError"""
    t = asyncio.create_task(worker(swallow=False))
    await asyncio.sleep(0.1)
    t.cancel()
    try:
        await t
    except asyncio.CancelledError:
        log("main: await t 抛出 CancelledError, t.cancelled() =", t.cancelled())

async def case2():
    """吞掉取消：asyncio.timeout 判断不出超时，代码以为一切正常"""
    try:
        async with asyncio.timeout(0.1):
            r = await worker(swallow=True)
        log("main: 没有 TimeoutError！拿到", r)
    except TimeoutError:
        log("main: TimeoutError")

async def case3():
    """清理期间再取消一次：finally 里的 await 也会被打断"""
    t = asyncio.create_task(worker(swallow=False))
    await asyncio.sleep(0.1)
    t.cancel()
    await asyncio.sleep(0.3)          # 此时 worker 正在 finally 里 sleep
    t.cancel()
    try:
        await t
    except asyncio.CancelledError:
        log("main: 第二次取消打断了清理")

asyncio.run({"1": case1, "2": case2, "3": case3}[sys.argv[1]]())
