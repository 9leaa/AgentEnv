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


async def t1():
    try:
        async with asyncio.TaskGroup() as tg:

            tg.create_task(
                job("A", 0.1, fail=True)
            )

            tg.create_task(
                job("B", 1, cleanup=0.3)
            )

            tg.create_task(
                job("C", 1)
            )

        log("（不会到这）")

    except* ValueError as eg:
        log("except* ValueError 收到:", eg.exceptions)


asyncio.run(t1())