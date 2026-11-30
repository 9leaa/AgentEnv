import asyncio
import time

T0 = time.monotonic()

def log(*a):
    print(f"  [{time.monotonic()-T0:4.2f}s]", *a)


async def job(name, delay, fail=False, cleanup=0.0):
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


async def g2():

    r = await asyncio.gather(
        job("A", 0.3),
        job("B", 0.1, fail=True),
        job("C", 0.2),
        return_exceptions=True
    )

    log("结果:", r)


asyncio.run(g2())