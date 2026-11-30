import asyncio
import contextlib

import redis.asyncio as redis

# 拿令牌
# k1 = 集合的key  argv1 == holder  argv2 = limit  argv3 = 租约毫秒
_ACQUIRE = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)

if redis.call('ZSCORE', KEYS[1], ARGV[1]) then
    redis.call('ZADD', KEYS[1], now + tonumber(ARGV[3]), ARGV[1])
    return 1
end

if redis.call('ZCARD', KEYS[1]) < tonumber(ARGV[2]) then
    redis.call('ZADD', KEYS[1], now + tonumber(ARGV[3]), ARGV[1])
    return 1
end
return 0
"""

#  数人数， 先清理过期的，再数数
_COUNT = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
return redis.call('ZCARD', KEYS[1])
"""

#ZSCORE是查key[1] 集合下Agrv1成员的分数
#ZREM是删除k1下 argv1成员
#zadd 是直接修改对应分数

_RENEW = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local s = redis.call('ZSCORE', KEYS[1], ARGV[1])
if (not s) or tonumber(s) <= now then
    redis.call('ZREM', KEYS[1], ARGV[1])
    return 0
end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[2]), ARGV[1])
return 1
"""

class GlobalTokens:
    def __init__(self, r, key, limit, lease_s=30.0):
        self.r = r
        self.key = key
        self.limit = limit
        self.lease_ms = int(lease_s * 1000)
        self._acq = self.r.register_script(_ACQUIRE)
        self._count = self.r.register_script(_COUNT)
        self._renew = self.r.register_script(_RENEW)

    async def try_acquire(self, holder):
        res = await self._acq(keys=[self.key], args=[holder, self.limit, self.lease_ms])
        return bool(res)

    async def count(self):
        return int(await self._count(keys=[self.key]))

    async def release(self, holder):
        removed = await self.r.zrem(self.key, holder)
        return removed == 1

    async def acquire(self, holder, timeout=None, poll=0.02):
        #采用轮询的方法来获取锁，只要没得到锁。就每隔20ms去查询
        try:
            async with asyncio.timeout(timeout):
                while not await self.try_acquire(holder):
                    await asyncio.sleep(poll)
        #这里收到取消可能有两种情况
        #1.在sleep中得到取消：那此时还没拿到令牌，直接外抛即可
        #2.在try_acquire中得到取消：此时可能已经拿到了令牌，但客户端还没来得及读到返回值就被取消
        #统一处理：都带一次release。(限制holder唯一【进程号+任务号】)
        except BaseException:
            await asyncio.shield(self.release(holder))
            raise

    async def renew(self, holder):
        res = await self._renew(keys=[self.key], args=[holder, self.lease_ms])
        return bool(res)

    @contextlib.asynccontextmanager
    async def slot(self, holder, timeout=None):
        await self.acquire(holder, timeout)

        async def keep():
            while True:
                await asyncio.sleep(self.lease_ms / 3000)
                if not await self.renew(holder):
                    return 

        k = asyncio.create_task(keep())
        try:
            yield
        finally:
            k.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await k
            await asyncio.shield(self.release(holder))
