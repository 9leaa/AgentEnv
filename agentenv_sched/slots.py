"""Per-backend token slots for the scheduler, built on agentenv_layer.tokens.GlobalTokens.

GlobalTokens.slot() raises if Redis is unreachable while it waits or releases. In the scheduler that
is costly: during a Redis failover every waiting worker would give its call back to the queue, and
only the Reclaimer picks such calls up again, one at a time. So here a Redis error while waiting just
means "try again", and a failed release is left to the lease (the holder disappears when it expires).
"""

import asyncio
import contextlib
import logging
from time import monotonic

from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeout

LOGGER = logging.getLogger(__name__)
REDIS_ERRORS = (RedisConnectionError, RedisTimeout)

# GlobalTokens' acquire, plus one rule: while KEYS[2] (the fence) exists, hand out no new token.
# A holder already in the set may still refresh. MasterWatch sets the fence after a Redis failover,
# because the new master may have lost the newest tokens and would otherwise give their slots away.
ACQUIRE_FENCED = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
if redis.call('ZSCORE', KEYS[1], ARGV[1]) then
    redis.call('ZADD', KEYS[1], now + tonumber(ARGV[3]), ARGV[1])
    return 1
end
if redis.call('EXISTS', KEYS[2]) == 1 then
    return 0
end
if redis.call('ZCARD', KEYS[1]) < tonumber(ARGV[2]) then
    redis.call('ZADD', KEYS[1], now + tonumber(ARGV[3]), ARGV[1])
    return 1
end
return 0
"""


# Process-wide cooldown after any Redis connection error (off while COOLDOWN_S is 0). A failover shows
# up first as connection errors, and every worker that talks to Redis sees them, so this starts the
# hold-back without waiting for MasterWatch to notice the new master.
COOLDOWN_S = 0.0
_quiet_until = 0.0


def set_cooldown(seconds):
    global COOLDOWN_S
    COOLDOWN_S = seconds


def note_redis_error():
    global _quiet_until
    if COOLDOWN_S:
        _quiet_until = max(_quiet_until, monotonic() + COOLDOWN_S)


async def try_acquire(tokens, holder, fence):
    if fence is None:
        return await tokens.try_acquire(holder)
    script = getattr(tokens, "_fenced", None) or tokens.r.register_script(ACQUIRE_FENCED)
    tokens._fenced = script
    return bool(await script(keys=[tokens.key, fence], args=[holder, tokens.limit, tokens.lease_ms]))


@contextlib.asynccontextmanager
async def slot(tokens, holder, poll=0.02, fence=None):
    if tokens is None:
        yield
        return
    try:
        while True:
            if monotonic() >= _quiet_until:
                try:
                    if await try_acquire(tokens, holder, fence):
                        break
                except REDIS_ERRORS:
                    note_redis_error()  # the acquire may have landed; release below covers a cancel
            await asyncio.sleep(poll)
    except BaseException:
        with contextlib.suppress(*REDIS_ERRORS):
            await asyncio.shield(tokens.release(holder))
        raise

    async def keep():
        while True:
            await asyncio.sleep(tokens.lease_ms / 3000)
            try:
                if not await tokens.renew(holder):
                    return
            except REDIS_ERRORS:
                continue

    renewing = asyncio.create_task(keep())
    try:
        yield
    finally:
        renewing.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await renewing
        try:
            await asyncio.shield(tokens.release(holder))
        except REDIS_ERRORS:
            LOGGER.warning("Token release for %s failed; it frees itself when its lease expires", holder)
