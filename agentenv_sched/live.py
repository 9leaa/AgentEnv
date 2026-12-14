"""Cap on the sandboxes that exist at once on each backend, shared by every scheduler process.

12-11: Ray's memory monitor ended 12 end-to-end runs. At each kill, 75-100 gVisor sandboxes (about
0.4 GB each) were alive on the node, against 64 trajectories per step. A sandbox holds a slot from before
its create request until its kill succeeds (or the server answers 404). Slots are entries of a Redis ZSET
that expire after the sandboxes' server-side timeout, so a slot whose holder crashed comes back on its own.
"""

import asyncio
import logging
from time import monotonic

from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeout

from agentenv_layer.tokens import GlobalTokens

LOGGER = logging.getLogger(__name__)

# Move a holder's slot to a new name with the same expiry (create attempt -> sandbox ID).
_RENAME = """
local s = redis.call('ZSCORE', KEYS[1], ARGV[1])
if not s then
    local t = redis.call('TIME')
    s = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000) + tonumber(ARGV[3])
end
redis.call('ZREM', KEYS[1], ARGV[1])
redis.call('ZADD', KEYS[1], s, ARGV[2])
return 1
"""


class LiveCap:
    def __init__(self, redis, keys, limits: dict[str, int], ttl_s: float = 16 * 60, poll: float = 0.25):
        # ttl_s: sandboxes are created with a 15 min timeout (Sandboxes._create_sandbox), so the server has
        # killed one whose slot expires.
        self.ttl_ms = int(ttl_s * 1000)
        self.poll = poll
        self.tokens = {backend: GlobalTokens(redis, keys.live(backend), limit, lease_s=ttl_s)
                       for backend, limit in limits.items() if limit > 0}
        self._rename = redis.register_script(_RENAME)

    async def acquire(self, backend: str, holder: str) -> None:
        tokens = self.tokens.get(backend)
        if tokens is None:
            return
        started = monotonic()
        while True:
            try:
                await tokens.acquire(holder, poll=self.poll)
                break
            except (RedisConnectionError, RedisTimeout):  # a Redis restart: keep waiting
                await asyncio.sleep(self.poll)
        waited = monotonic() - started
        if waited > 1:
            LOGGER.info("Waited %.1f s for a sandbox slot on %s", waited, backend)

    async def rename(self, backend: str, holder: str, new: str) -> None:
        tokens = self.tokens.get(backend)
        if tokens is None:
            return
        try:
            await self._rename(keys=[tokens.key], args=[holder, new, self.ttl_ms])
        except (RedisConnectionError, RedisTimeout) as error:  # the slot then expires with its old name
            LOGGER.info("Could not rename sandbox slot %s on %s: %r", holder, backend, error)

    async def release(self, backend: str, holder: str) -> None:
        tokens = self.tokens.get(backend)
        if tokens is None:
            return
        try:
            await tokens.release(holder)
        except (RedisConnectionError, RedisTimeout) as error:
            LOGGER.info("Could not release sandbox slot %s on %s: %r", holder, backend, error)

    async def count(self, backend: str) -> int:
        tokens = self.tokens.get(backend)
        return 0 if tokens is None else await tokens.count()
