import asyncio, time, redis.asyncio as aioredis
async def main():
    r = aioredis.Redis(port=6391)
    await r.delete("c")
    t = time.monotonic()
    for _ in range(2000): await r.incr("c")
    a = time.monotonic()-t
    t = time.monotonic()
    p = r.pipeline(transaction=False)
    for _ in range(2000): p.incr("c")
    res = await p.execute()
    b = time.monotonic()-t
    print(f"逐条 2000 次 INCR: {a*1000:.0f} ms；pipeline: {b*1000:.0f} ms；pipeline 返回 {len(res)} 个结果，最后一个 {res[-1]}")
    await r.aclose()
asyncio.run(main())
