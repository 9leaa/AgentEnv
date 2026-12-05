"""OpenSandbox operations shared by workers handling stateful trajectories."""

from datetime import timedelta

from code_interpreter import CodeInterpreter, SupportedLanguage
from code_interpreter.adapters.factory import AdapterFactory
from code_interpreter.models.code import CodeContext
from opensandbox import Sandbox, SandboxManager
from opensandbox.config import ConnectionConfig
from opensandbox.models.sandboxes import SandboxEndpoint

from agentenv_sched.timing import phase

IMAGE = "opensandbox/code-interpreter:v1.1.0"


class ExecutionUnconfirmed(RuntimeError):
    pass


def check_execution(result, expect_stdout):
    if expect_stdout and result["status"] == "ok" and not result["stdout"].strip():
        raise ExecutionUnconfirmed("required stdout was missing")


class Sandboxes:
    def __init__(self, domains: dict[str, str], api_key: str | None, run_name: str):
        self.configs = {
            backend: ConnectionConfig(domain=domain, api_key=api_key, disable_metrics=True)
            for backend, domain in domains.items()
        }
        self.run_name = run_name

    async def open(self, backend):
        return await Sandbox.create(
            IMAGE,
            connection_config=self.configs[backend],
            entrypoint=["/opt/code-interpreter/code-interpreter.sh"],
            metadata={"purpose": "agentenv-sched", "run": self.run_name},
            timeout=timedelta(minutes=15),
            ready_timeout=timedelta(seconds=60),
        )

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
                        endpoint = await sandbox.get_endpoint(44772)
                        return sandbox.id, ctx.id, endpoint.model_dump_json()
            except BaseException:
                await sandbox.destroy()
                raise

    async def run(self, backend: str, sandbox_id: str, ctx_id: str, code: str, call_id: str, endpoint: str) -> dict:
        context = CodeContext(id=ctx_id, language=SupportedLanguage.PYTHON)
        with phase("sandbox_connect", call_id, backend):
            target = SandboxEndpoint.model_validate_json(endpoint)
            codes = AdapterFactory(self.configs[backend]).create_code_execution_service(target)
        try:
            with phase("code_run", call_id, backend):
                execution = await codes.run(code, context=context)
        finally:
            await codes.aclose()
        if execution.error and execution.error.name in {"KernelAcknowledgmentTimeout", "KernelDisconnected"}:
            raise ExecutionUnconfirmed(execution.error.name)
        return {
            "status": "code_error" if execution.error else "ok",
            "stdout": "".join(message.text for message in execution.logs.stdout),
            "stderr": "".join(message.text for message in execution.logs.stderr),
            "error": execution.error.model_dump(mode="json") if execution.error else None,
        }

    async def destroy(self, backend: str, sandbox_id: str) -> None:
        manager = await SandboxManager.create(self.configs[backend])
        async with manager:
            await manager.kill_sandbox(sandbox_id)

    async def canary(self, backend):
        sandbox = await self.open(backend)
        async with sandbox:
            try:
                endpoint = (await sandbox.get_endpoint(44772)).endpoint
            except BaseException:
                await sandbox.destroy()
                raise
        return sandbox.id, endpoint
