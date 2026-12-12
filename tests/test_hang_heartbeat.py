"""The heartbeat line tells a stopped event loop from one that is only waiting."""

import asyncio
import os
import re
import tempfile
import threading
import time
import unittest

os.environ["AGENTENV_HANG_DIR"] = tempfile.mkdtemp()
from agentenv_tools import hang_dump  # noqa: E402


class HeartbeatTest(unittest.TestCase):
    def test_waiting_loop_answers_and_blocked_loop_does_not(self):
        hang_dump.HEARTBEAT_S = 0.1
        loop = asyncio.new_event_loop()
        threading.Thread(target=loop.run_forever, daemon=True).start()

        async def register():
            hang_dump.note_loop()
        asyncio.run_coroutine_threadsafe(register(), loop).result(2)
        time.sleep(0.3)
        hang_dump.heartbeat_line()  # sends the first probe
        time.sleep(0.2)
        waiting = hang_dump.heartbeat_line()
        self.assertRegex(waiting, r"beat_age=0s probe=lag 0\.\d+s running=True")

        loop.call_soon_threadsafe(time.sleep, 1.5)  # the loop's thread is now stuck, as in a hang
        time.sleep(0.3)
        hang_dump.heartbeat_line()
        time.sleep(1.0)
        stuck = hang_dump.heartbeat_line()
        self.assertRegex(stuck, r"probe=unanswered \d+s")
        self.assertGreaterEqual(int(re.search(r"beat_age=(\d+)s", stuck).group(1)), 1)
        loop.call_soon_threadsafe(loop.stop)


if __name__ == "__main__":
    unittest.main()
