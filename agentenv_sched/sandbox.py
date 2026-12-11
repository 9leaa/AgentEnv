"""OpenSandbox operations shared by workers handling stateful trajectories."""

import asyncio
from datetime import timedelta
import json
import logging
from time import monotonic
from uuid import uuid4

from code_interpreter import CodeInterpreter, SupportedLanguage
from code_interpreter.adapters.factory import AdapterFactory
from code_interpreter.models.code import CodeContext
from opensandbox import Sandbox, SandboxManager
from opensandbox.config import ConnectionConfig
from opensandbox.models.sandboxes import SandboxEndpoint, SandboxFilter

from agentenv_sched.timing import phase

IMAGE = "opensandbox/code-interpreter:v1.1.0"
LOGGER = logging.getLogger(__name__)
UNACKNOWLEDGED = {"KernelAcknowledgmentTimeout", "KernelDisconnected"}
MARK = "# agentenv-call "
# execd refuses a cell while an earlier request still holds the kernel's lock (TryLock in
# components/execd/pkg/runtime/jupyter.go runJupyterCode), before anything reaches the kernel, so a
# refused cell can be sent again. It happens after we give up on a request that execd is still serving.
BUSY = "session is busy"


def status_code(error):
    return getattr(error, "status_code", None) or getattr(getattr(error, "error", None), "status_code", None)


def busy(error) -> bool:
    value = error.get("value") if isinstance(error, dict) else getattr(error, "value", None)
    return BUSY in str(value or "")

# Installed once per context. IPython hooks record, for every cell whose last line is MARK + call ID,
# the stdout/stderr it wrote and whether it raised. The cell itself runs unchanged (the mark is a
# comment), so tracebacks and display keep their usual line numbers.
# With a cell limit (seconds, 0 = none) a marked cell that runs longer gets TimeoutError raised inside it by
# SIGALRM: the call ends as an ordinary code error the model sees, the kernel and its variables stay, and the
# backend is not blamed. 12-09 end-to-end run: model code such as `[p for p in primes if p + 2 in primes]`
# ran past the 15 s execution budget, which counted as a backend failure, was retried three times, opened
# the gVisor breakers and turned other trajectories' calls into infra errors.
RECORDER = """
def _agentenv_install():
    import signal, sys
    ip = get_ipython()
    if hasattr(ip, "_agentenv_calls"):
        return
    calls = ip._agentenv_calls = {}

    class Tee:
        def __init__(self, inner, parts):
            self.inner, self.parts = inner, parts
        def write(self, text):
            self.parts.append(text)
            return self.inner.write(text)
        def __getattr__(self, name):
            return getattr(self.inner, name)

    def pre(info):
        last = (info.raw_cell or "").rstrip().rsplit("\\n", 1)[-1]
        if last.startswith("%(mark)s"):
            call = last[len("%(mark)s"):].strip()
            record = calls[call] = {"stdout": [], "stderr": [], "done": False, "error": None}
            ip._agentenv_streams = (call, sys.stdout, sys.stderr)
            sys.stdout, sys.stderr = Tee(sys.stdout, record["stdout"]), Tee(sys.stderr, record["stderr"])
            if %(limit)d:
                signal.alarm(%(limit)d)
            while len(calls) > 64:
                calls.pop(next(iter(calls)))

    def post(result):
        current = getattr(ip, "_agentenv_streams", None)
        if current:
            if %(limit)d:
                signal.alarm(0)
            call, sys.stdout, sys.stderr = current
            ip._agentenv_streams = None
            error = result.error_in_exec or result.error_before_exec
            calls[call].update(done=True, error=type(error).__name__ if error else None)

    def expired(signum, frame):
        raise TimeoutError("code ran longer than %(limit)d s and was stopped")

    if %(limit)d:
        signal.signal(signal.SIGALRM, expired)
    ip.events.register("pre_run_cell", pre)
    ip.events.register("post_run_cell", post)
_agentenv_install()
del _agentenv_install
"""


def recorder(limit_s: int = 0) -> str:
    return RECORDER % {"mark": MARK, "limit": int(limit_s)}

READBACK = """import json as _agentenv_json
print(_agentenv_json.dumps(getattr(get_ipython(), "_agentenv_calls", {}).get(%r, "absent")
                           if hasattr(get_ipython(), "_agentenv_calls") else "no-recorder"))
del _agentenv_json"""


class ExecutionUnconfirmed(RuntimeError):
    pass


def check_execution(result, expect_stdout):
    if expect_stdout and result["status"] == "ok" and not result["stdout"].strip():
        raise ExecutionUnconfirmed("required stdout was missing")


class Sandboxes:
    # execd waits this long for the kernel to acknowledge a cell (default 5 s). Lost acknowledgments are
    # lost, not late (12-09 report, E): 1 s finds them as often as 5 s, and a readback recovers the result.
    EXECD_ENV = {"EXECD_JUPYTER_EXECUTE_ACKNOWLEDGMENT_TIMEOUT": "1s"}

    def __init__(self, domains: dict[str, str], api_key: str | None, run_name: str, execd_env=None,
                 create_limit: int = 0, request_timeout_s: float | None = None, ready_timeout_s: float = 60,
                 cell_limit_s: int = 0, live=None):
        # request_timeout_s: the SDK's HTTP timeout (default 30 s). 12-09 capacity check: with 15 creates in
        # flight on one dockerd a create takes 20-60 s, so a 30 s client timeout fails creates that the server
        # then finishes anyway (orphans).
        extra = {"request_timeout": timedelta(seconds=request_timeout_s)} if request_timeout_s else {}
        self.configs = {
            backend: ConnectionConfig(domain=domain, api_key=api_key, disable_metrics=True, **extra)
            for backend, domain in domains.items()
        }
        self.run_name = run_name
        self.readback_s = 10.0
        self.execd_env = self.EXECD_ENV if execd_env is None else execd_env
        self._reapers = set()
        # Creates in flight per backend in this process (0 = no cap). 12-09 end-to-end calibration: 480
        # trajectories opening sessions at once drove the shared dockerd to load 70, create p50 19 s and many
        # 30 s request timeouts; every failed create also queued four orphan lookups, which timed out too.
        self._create_slots = {b: asyncio.Semaphore(create_limit) for b in domains} if create_limit else {}
        self._lookup_slots = {b: asyncio.Semaphore(1) for b in domains}  # orphan lookups: one at a time
        # How long a new sandbox's code interpreter may take to answer its health check (12-09 smoke: 18 of
        # 64 sessions timed out at 60 s while the daemon was busy).
        self.ready_timeout_s = ready_timeout_s
        self.recorder = recorder(cell_limit_s)
        self.live = live  # agentenv_sched.live.LiveCap: sandboxes alive at once per backend (None = no cap)

    # A create request the client gave up on can still finish on the server (12-09 report §7.3: 17 leftover
    # containers from 9 timed-out creates). Each request carries its own attempt label, so after a failure the
    # sandbox it may have made is found by that label and killed. It can appear after the client's error, so
    # the lookup runs in the background a few times.
    ORPHAN_CHECKS_S = (0, 5, 15, 45)

    async def open(self, backend):
        attempt = uuid4().hex
        if self.live:  # before the create slot, so a wait for room does not hold one
            await self.live.acquire(backend, attempt)
        try:
            slots = self._create_slots.get(backend)
            if slots is None:
                sandbox = await self._create_sandbox(backend, attempt)
            else:
                async with slots:
                    sandbox = await self._create_sandbox(backend, attempt)
        except BaseException:
            if self.live:
                await asyncio.shield(self.live.release(backend, attempt))
            raise
        if self.live:
            await asyncio.shield(self.live.rename(backend, attempt, sandbox.id))
        return sandbox

    async def _forget(self, backend, sandbox_id):
        if self.live:
            await asyncio.shield(self.live.release(backend, sandbox_id))

    async def _create_sandbox(self, backend, attempt):
        try:
            return await Sandbox.create(
                IMAGE,
                connection_config=self.configs[backend],
                entrypoint=["/opt/code-interpreter/code-interpreter.sh"],
                metadata={"purpose": "agentenv-sched", "run": self.run_name, "attempt": attempt},
                env=self.execd_env or None,
                timeout=timedelta(minutes=15),
                ready_timeout=timedelta(seconds=self.ready_timeout_s),
            )
        except BaseException:  # only a request that was sent can leave a sandbox behind
            self._spawn(self.reap_attempt(backend, attempt))
            raise

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self._reapers.add(task)
        task.add_done_callback(self._reapers.discard)

    async def reap_attempt(self, backend, attempt, checks=None) -> int:
        """Kill every sandbox labelled with this create attempt; returns how many were killed."""
        killed = 0
        last = 0.0
        for at in self.ORPHAN_CHECKS_S if checks is None else checks:
            await asyncio.sleep(at - last)
            last = at
            try:
                async with self._lookup_slots.get(backend) or asyncio.Semaphore(1):
                    manager = await SandboxManager.create(self.configs[backend])
                    async with manager:
                        found = await manager.list_sandbox_infos(SandboxFilter(metadata={"attempt": attempt}))
                        for info in found.sandbox_infos:
                            await manager.kill_sandbox(info.id)
                            killed += 1
                            LOGGER.info("Killed sandbox %s left by a failed create on %s", info.id, backend)
            except Exception as error:  # the backend may be down; later checks or the server's TTL catch it
                LOGGER.info("Orphan check for attempt %s on %s failed: %r", attempt, backend, error)
        return killed

    async def aclose_reapers(self):
        """Wait for pending orphan checks (call at shutdown so their kills are not cancelled)."""
        if self._reapers:
            await asyncio.gather(*self._reapers, return_exceptions=True)

    async def create(self, backend: str, call_id: str) -> tuple[str, str, str]:
        with phase("sandbox_create", call_id, backend):
            sandbox = await self.open(backend)
        async with sandbox:
            try:
                with phase("context_init", call_id, backend):
                    async with await CodeInterpreter.create(sandbox=sandbox) as interpreter:
                        ctx = await interpreter.codes.create_context(SupportedLanguage.PYTHON)
                        if not ctx.id:
                            raise RuntimeError(f"interpreter returned no context ID for sandbox {sandbox.id}")
                        await self.install_recorder(interpreter.codes, ctx)
                        endpoint = await sandbox.get_endpoint(44772)
                        return sandbox.id, ctx.id, endpoint.model_dump_json()
            except BaseException:
                await sandbox.destroy()
                await self._forget(backend, sandbox.id)
                raise

    async def install_recorder(self, codes, ctx):
        failed = 0
        async with asyncio.timeout(40):
            while failed < 3:  # idempotent, so an unacknowledged or stuck install is simply sent again
                try:
                    # execd 1.1.0 can leave a finished run's stream open forever (12-09 report, H), so bound it.
                    async with asyncio.timeout(10):
                        execution = await codes.run(self.recorder, context=ctx)
                except TimeoutError:
                    failed += 1
                    continue
                if not execution.error:
                    return
                if busy(execution.error):  # the install we gave up on is still running
                    await asyncio.sleep(0.25)
                    continue
                if execution.error.name not in UNACKNOWLEDGED:
                    raise RuntimeError(f"recorder install failed: {execution.error.name}: {execution.error.value}")
                failed += 1
        raise RuntimeError("recorder install was never acknowledged")

    async def execute_when_free(self, backend, ctx_id, code, call_id, endpoint, tries=40) -> dict:
        """execute(), sent again while execd says the kernel is busy with an earlier request."""
        for _ in range(tries - 1):
            result = await self.execute(backend, ctx_id, code, call_id, endpoint)
            if not busy(result["error"]):
                return result
            LOGGER.info("Call %s: kernel busy with an earlier request; sending again", call_id)
            await asyncio.sleep(0.25)
        return await self.execute(backend, ctx_id, code, call_id, endpoint)

    async def execute(self, backend, ctx_id, code, call_id, endpoint) -> dict:
        """One execute request; the error name tells an unacknowledged run from a finished one."""
        context = CodeContext(id=ctx_id, language=SupportedLanguage.PYTHON)
        with phase("sandbox_connect", call_id, backend):
            target = SandboxEndpoint.model_validate_json(endpoint)
            codes = AdapterFactory(self.configs[backend]).create_code_execution_service(target)
        try:
            with phase("code_run", call_id, backend):
                execution = await codes.run(code, context=context)
        finally:
            await codes.aclose()
        return {
            "status": "code_error" if execution.error else "ok",
            "stdout": "".join(message.text for message in execution.logs.stdout),
            "stderr": "".join(message.text for message in execution.logs.stderr),
            "error": execution.error.model_dump(mode="json") if execution.error else None,
        }

    async def readback(self, backend, ctx_id, call_id, endpoint):
        """What the kernel recorded for call_id: a record dict, "absent", "no-recorder" or None (unreadable).

        A readback has no side effects, so it is resent until readback_s runs out: one queued behind a
        long cell gets no acknowledgment until that cell ends, and a record still running is read again.
        """
        deadline = monotonic() + self.readback_s
        while True:
            result = await self.execute_when_free(backend, ctx_id, READBACK % call_id, call_id, endpoint)
            if result["status"] == "ok":
                try:
                    record = json.loads(result["stdout"].strip().splitlines()[-1])
                except (IndexError, ValueError):
                    return None
                if not (isinstance(record, dict) and not record["done"] and monotonic() < deadline):
                    return record
                await asyncio.sleep(0.25)
            elif (result["error"] or {}).get("name") not in UNACKNOWLEDGED or monotonic() >= deadline:
                return None

    async def run(self, backend: str, sandbox_id: str, ctx_id: str, code: str, call_id: str, endpoint: str) -> dict:
        marked = f"{code}\n{MARK}{call_id}"
        for attempt in range(2):
            result = await self.execute_when_free(backend, ctx_id, marked, call_id, endpoint)
            name = (result["error"] or {}).get("name")
            if name not in UNACKNOWLEDGED:
                return result
            # execd lost the kernel's reply. Ask the same kernel whether the cell ran before moving anything.
            record = await self.readback(backend, ctx_id, call_id, endpoint)
            if isinstance(record, dict) and record["done"] and record["error"] is None:
                LOGGER.info("Call %s: %s, result read back from the kernel", call_id, name)
                return {"status": "ok", "stdout": "".join(record["stdout"]), "stderr": "".join(record["stderr"]),
                        "error": None, "readback": "recorded"}
            if record == "absent" and attempt == 0:
                # The readback went out 5 s after the lost cell, so a cell the kernel got would be recorded.
                LOGGER.info("Call %s: %s and the kernel has no record of it; retrying in place", call_id, name)
                continue
            raise ExecutionUnconfirmed(f"{name}; readback={record if isinstance(record, str) else 'error'}")
        raise ExecutionUnconfirmed("unacknowledged twice and never recorded")

    async def destroy(self, backend: str, sandbox_id: str) -> None:
        manager = await SandboxManager.create(self.configs[backend])
        try:
            async with manager:
                await manager.kill_sandbox(sandbox_id)
        except Exception as error:
            if status_code(error) == 404:  # gone already (its server-side timeout, or an earlier kill)
                await self._forget(backend, sandbox_id)
            raise
        await self._forget(backend, sandbox_id)

    async def canary(self, backend):
        sandbox = await self.open(backend)
        async with sandbox:
            try:
                endpoint = (await sandbox.get_endpoint(44772)).endpoint
            except BaseException:
                await sandbox.destroy()
                await self._forget(backend, sandbox.id)
                raise
        return sandbox.id, endpoint
