"""Per-backend token slots for the scheduler, built on agentenv_layer.tokens.GlobalTokens.

GlobalTokens.slot() raises if Redis is unreachable while it waits or releases. In the scheduler that
is costly: during a Redis failover every waiting worker would give its call back to the queue, and
only the Reclaimer picks such calls up again, one at a time. So here a Redis error while waiting just
means "try again", and a failed release is left to the lease (the holder disappears when it expires).
"""

import asyncio
import contextlib
import logging

from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeout

LOGGER = logging.getLogger(__name__)
REDIS_ERRORS = (RedisConnectionError, RedisTimeout)


@contextlib.asynccontextmanager
async def slot(tokens, holder, poll=0.02):
    if tokens is None:
        yield
        return
    try:
        while True:
            try:
                if await tokens.try_acquire(holder):
                    break
            except REDIS_ERRORS:
                pass  # the acquire may still have landed; release below covers that if we are cancelled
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
