import asyncio


async def body():

    async with asyncio.timeout(0.1):

        try:
            print("body 开始工作")
            await asyncio.sleep(10)

        finally:
            print("开始清理资源")
            await asyncio.sleep(0.2)
            print("资源清理完成")


async def main():

    t = asyncio.create_task(body())

    # 0.15 秒后，外部再次取消 body
    await asyncio.sleep(0.15)

    print("外部再次调用 cancel()")
    t.cancel()

    try:
        await t

    except TimeoutError:
        print("最终收到 TimeoutError")

    except asyncio.CancelledError:
        print("最终收到 CancelledError（外部取消优先）")


asyncio.run(main())