import asyncio
import time

T0 = time.monotonic()

def log(*a):
    print(f"  [{time.monotonic()-T0:4.2f}s]", *a)


async def job(name, delay, fail=False, cleanup=0.0):
    """睡 delay 秒后返回或抛错；被取消时 finally 里清理 cleanup 秒"""
    try:
        await asyncio.sleep(delay)

        if fail:
            log(f"{name}: 抛出 ValueError")
            raise ValueError(name)

        log(f"{name}: 完成")
        return name

    except asyncio.CancelledError:
        log(f"{name}: 被取消")
        raise

    finally:
        if cleanup:
            await asyncio.sleep(cleanup)
            log(f"{name}: 清理完")


async def g1():
    ts = [
        asyncio.create_task(job("A", 0.1, fail=True)),
        asyncio.create_task(job("B", 0.5))
    ]

    try:
        await asyncio.gather(*ts)

    except ValueError as e:
        log("调用方收到", repr(e), "| B 此时 done =", ts[1].done())

    await asyncio.sleep(0.6)

    log(
        "B 最后 cancelled =",
        ts[1].cancelled(),
        "result =",
        ts[1].result()
    )


asyncio.run(g1())