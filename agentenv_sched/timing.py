from contextlib import contextmanager
import logging
import time

LOGGER = logging.getLogger(__name__)


def record(name: str, call_id: str, backend: str, elapsed_ms: float):
    """A completed phase timed elsewhere, in the same log format as phase()."""
    LOGGER.info("call=%s backend=%s phase=%s event=%s elapsed_ms=%.1f", call_id, backend, name, "complete", elapsed_ms)


@contextmanager
def phase(name: str, call_id: str, backend: str):
    started = time.monotonic()
    LOGGER.info("call=%s backend=%s phase=%s event=start", call_id, backend, name)
    outcome = "interrupted"
    try:
        yield
        outcome = "complete"
    finally:
        elapsed_ms = (time.monotonic() - started) * 1000
        LOGGER.info(
            "call=%s backend=%s phase=%s event=%s elapsed_ms=%.1f",
            call_id, backend, name, outcome, elapsed_ms,
        )
