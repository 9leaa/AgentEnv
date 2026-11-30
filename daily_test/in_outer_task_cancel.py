import asyncio

async def a5():
    async def inner():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            print("inner 也被取消了")
            raise

    inner_t = None

    async def outer():
        nonlocal inner_t
        inner_t = asyncio.create_task(inner())
        await inner_t

    t = asyncio.create_task(outer()) 

    await asyncio.sleep(0.05)

    t.cancel()

    try:
        await t
    except asyncio.CancelledError:
        print(
            "outer cancelled =", t.cancelled(),
            "| inner cancelled =", inner_t.cancelled()
        )


asyncio.run(a5())