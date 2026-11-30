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

async def t2():

    async def bad_type():
        await asyncio.sleep(0.1)
        raise TypeError("T")

    try:
        async with asyncio.TaskGroup() as tg:

            tg.create_task(
                job("A", 0.1, fail=True)
            )

            tg.create_task(
                bad_type()
            )

    except* ValueError as eg:
        log("ValueError 组:", eg.exceptions)

    except* TypeError as eg:
        log("TypeError 组:", eg.exceptions)