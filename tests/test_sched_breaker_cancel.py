"""A call cancelled by its deadline while creating a session must not count against the backend."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest import mock

from agentenv_sched.worker import Worker


def worker(create):
    w = object.__new__(Worker)
    w.sessions = SimpleNamespace(get=mock.AsyncMock(return_value={}), reserve=mock.AsyncMock(return_value="g1"),
                                 release=mock.AsyncMock(), activate=mock.AsyncMock())
    w.sandboxes = SimpleNamespace(configs={"g1": None}, create=create, destroy=mock.AsyncMock())
    w.recovery = SimpleNamespace(eligible=mock.AsyncMock(return_value=["g1"]), failure=mock.Mock())
    w.placement = None
    w.redis = SimpleNamespace(zadd=mock.AsyncMock(), zrem=mock.AsyncMock())
    w.keys = SimpleNamespace(creating=lambda backend: f"creating:{backend}")
    return w


CALL = SimpleNamespace(traj_id="t1", pool="gvisor", requirement=None, call_id="t1:1")


class BreakerCancelTest(unittest.IsolatedAsyncioTestCase):
    async def test_deadline_during_create_is_not_a_backend_failure(self):
        async def waits_for_a_slot(backend, call_id):
            await asyncio.sleep(10)
        w = worker(waits_for_a_slot)
        with self.assertRaises(TimeoutError):
            async with asyncio.timeout(0.05):
                await w.get_or_create(CALL, "owner")
        w.recovery.failure.assert_not_called()
        w.sessions.release.assert_awaited_once()  # the reservation is still given back

    async def test_a_create_error_still_counts(self):
        async def fails(backend, call_id):
            raise ConnectionError("backend down")
        w = worker(fails)
        with self.assertRaises(ConnectionError):
            await w.get_or_create(CALL, "owner")
        w.recovery.failure.assert_called_once_with("g1")


if __name__ == "__main__":
    unittest.main()
