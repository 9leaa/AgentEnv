import asyncio, redis.asyncio as aioredis
from redis.asyncio import BlockingConnectionPool, ConnectionPool

async def main():
    r = aioredis.Redis(port=6391)
    print("默认 max_connections =", r.connection_pool.max_connections)
    await asyncio.gather(*(r.get("x") for _ in range(50)))
    print("50 个并发 GET 后池里建了几条连接:", len(r.connection_pool._available_connections) + len(r.connection_pool._in_use_connections))
    await r.aclose()

    r = aioredis.Redis(connection_pool=ConnectionPool(port=6391, max_connections=5))
    try:
        await asyncio.gather(*(r.blpop("nokey", timeout=0.2) for _ in range(10)))
    except Exception as e:
        print("ConnectionPool(max=5) 并发 10 个:", type(e).__name__, e)
    await r.aclose()

    r = aioredis.Redis(connection_pool=BlockingConnectionPool(port=6391, max_connections=5, timeout=5))
    import time; t=time.monotonic()
    await asyncio.gather(*(r.blpop("nokey", timeout=0.2) for _ in range(10)))
    print(f"BlockingConnectionPool(max=5) 并发 10 个 BLPOP(0.2s): 用时 {time.monotonic()-t:.2f}s")
    await r.aclose()
asyncio.run(main())
