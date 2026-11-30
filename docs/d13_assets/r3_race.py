import asyncio, redis.asyncio as aioredis
from redis.exceptions import WatchError
LIMIT, N = 10, 50

async def naive(r):                       # 先读再判断再写，两步之间会被别人插队
    n = int(await r.get("tok") or 0)
    if n < LIMIT:
        await r.incr("tok"); return True
    return False

async def multi_only(r):                  # MULTI/EXEC：命令先排队，EXEC 时才一起执行
    p = r.pipeline(transaction=True)
    p.get("tok"); p.incr("tok")
    got, after = await p.execute()        # 拿到 GET 结果时 INCR 已经做完了
    if after > LIMIT:
        await r.decr("tok"); return False # 只能事后撤销
    return True

async def watch_cas(r):                   # WATCH + MULTI：乐观锁，被改了就重试
    retries = 0
    async with r.pipeline(transaction=True) as p:
        while True:
            try:
                await p.watch("tok")
                n = int(await p.get("tok") or 0)
                if n >= LIMIT:
                    await p.unwatch(); return False, retries
                p.multi(); p.incr("tok")
                await p.execute(); return True, retries
            except WatchError:
                retries += 1

LUA = """
local n = tonumber(redis.call('GET', KEYS[1]) or '0')
if n < tonumber(ARGV[1]) then redis.call('INCR', KEYS[1]); return 1 end
return 0
"""

async def run(name, fn, r):
    await r.delete("tok")
    res = await asyncio.gather(*(fn(r) for _ in range(N)))
    if name == "WATCH+MULTI":
        ok = sum(x[0] for x in res); extra = f"，重试共 {sum(x[1] for x in res)} 次"
    else:
        ok = sum(bool(x) for x in res); extra = ""
    print(f"{name:12s} 成功拿到 {ok:2d} 个（上限 {LIMIT}），Redis 里 tok={await r.get('tok')}{extra}")

async def main():
    r = aioredis.Redis(port=6391, max_connections=100)
    await run("naive", naive, r)
    await run("MULTI/EXEC", multi_only, r)
    await run("WATCH+MULTI", watch_cas, r)
    script = r.register_script(LUA)
    await run("Lua", lambda r: script(keys=["tok"], args=[LIMIT]), r)
    await r.aclose()
asyncio.run(main())
