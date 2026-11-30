import asyncio

async def a6():
    done = []

    async def cleanup():
        await asyncio.sleep(0.3)
        done.append("cleanup 跑完")
        print("cleanup 跑完")

    async def outer():
        try:
            await asyncio.shield(cleanup())

        except asyncio.CancelledError:
            print("outer 仍然收到 cancellederror")
            raise

    t = asyncio.create_task(outer())

    await asyncio.sleep(0.05)

    t.cancel()

    try:
        await t
    except asyncio.CancelledError:
        pass

    await asyncio.sleep(0.4)

    print("结果 ", done)

asyncio.run(a6())