"""OpenSandbox operations shared by workers handling stateful trajectories."""

from datetime import timedelta

from code_interpreter import CodeInterpreter, SupportedLanguage
from code_interpreter.models.code import CodeContext
from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig

from agentenv_sched.timing import phase

IMAGE = "opensandbox/code-interpreter:v1.1.0"


class Sandboxes:
    def __init__(self, domains: dict[str, str], api_key: str | None, run_name: str):
        self.configs = {
            backend: ConnectionConfig(domain=domain, api_key=api_key, disable_metrics=True)
            for backend, domain in domains.items()
        }
        self.run_name = run_name

    async def create(self, backend: str, call_id: str) -> tuple[str, str]:
        with phase("sandbox_create", call_id, backend):
            sandbox = await Sandbox.create(
                IMAGE,
                connection_config=self.configs[backend],
                entrypoint=["/opt/code-interpreter/code-interpreter.sh"],
                metadata={"purpose": "agentenv-sched-s3", "run": self.run_name},
                timeout=timedelta(minutes=15),
                ready_timeout=timedelta(seconds=60),
            )
        async with sandbox:
            try:
                with phase("context_init", call_id, backend):
                    async with await CodeInterpreter.create(sandbox=sandbox) as interpreter:
                        ctx = await interpreter.codes.create_context(SupportedLanguage.PYTHON)
                        if not ctx.id:
                            raise RuntimeError(f"interpreter returned no context ID for sandbox {sandbox.id}")
                        return sandbox.id, ctx.id
            except BaseException:
                await sandbox.destroy()
                raise

    async def run(self, backend: str, sandbox_id: str, ctx_id: str, code: str, call_id: str) -> dict:
        with phase("sandbox_connect", call_id, backend):
            sandbox = await Sandbox.connect(
                sandbox_id, connection_config=self.configs[backend], skip_health_check=True,
            )
        async with sandbox, await CodeInterpreter.create(sandbox=sandbox, skip_health_check=True) as interpreter:
            context = CodeContext(id=ctx_id, language=SupportedLanguage.PYTHON)
            with phase("code_run", call_id, backend):
                execution = await interpreter.codes.run(code, context=context)
        return {
            "status": "code_error" if execution.error else "ok",
            "stdout": "".join(message.text for message in execution.logs.stdout),
            "stderr": "".join(message.text for message in execution.logs.stderr),
            "error": execution.error.model_dump(mode="json") if execution.error else None,
        }

    async def destroy(self, backend: str, sandbox_id: str) -> None:
        sandbox = await Sandbox.connect(
            sandbox_id, connection_config=self.configs[backend], skip_health_check=True,
        )
        async with sandbox:
            await sandbox.destroy()
