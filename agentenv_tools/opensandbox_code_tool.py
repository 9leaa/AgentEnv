import base64
import json                                                      # ★
import os                                                        # ★
import time
from datetime import timedelta
from uuid import uuid4

from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig
from opensandbox.models.execd import RunCommandOpts
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse

INFRA_TEXT = "工具执行环境异常"
BAD_ARGS_TEXT = '参数错误：需要 {"code": "<python 代码>"}'


def wrap_code(code: str) -> str:
    """代码转 base64 → 沙箱里解码成文件 → python3 执行；完全不碰 shell 引号"""
    b64 = base64.b64encode(code.encode()).decode()
    return f"printf %s '{b64}' | base64 -d > /tmp/agentenv_main.py && python3 /tmp/agentenv_main.py"


def join_lines(msgs) -> str:                                     # ★
    """execd 按行返回输出，每条消息是一行（不带换行符），拼回原样"""
    return "\n".join(m.text.rstrip("\n") for m in msgs)


def parse_oom_kill(text: str):
    """从 cgroup v2 memory.events 里取 oom_kill 计数；没有这一行返回 None"""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "oom_kill":
            return int(parts[1])
    return None


def exc_info(e) -> dict:                                         # D13：诊断用，记录异常类链和 SDK 内抛出位置
    chain, cur = [], e
    while cur is not None and len(chain) < 5:
        chain.append(type(cur).__name__)
        cur = cur.__cause__ or cur.__context__
    where = None
    tb = e.__traceback__
    while tb is not None:                                        # 取最深一层 opensandbox 自己的帧（不含生成的 api 客户端）
        fn = tb.tb_frame.f_code.co_filename
        if "/opensandbox/" in fn and "/api/" not in fn:
            where = f"{fn.split('/opensandbox/')[-1]}:{tb.tb_lineno}:{tb.tb_frame.f_code.co_name}"
        tb = tb.tb_next
    return {"error_chain": chain, "error_where": where}


class OpenSandboxCodeTool(BaseTool):
    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        # D13：request_timeout 可配（SDK 默认 30 s，见 D13 第 1 节），infra_retries 可配（默认 1 = 原行为）
        self.conn = ConnectionConfig(domain=config.get("domain", "127.0.0.1:18090"), protocol="http",
                                     request_timeout=timedelta(seconds=float(config.get("request_timeout", 30))))
        self.infra_retries = int(config.get("infra_retries", 1))
        self.image = config.get("image", "python:3.12-slim")
        self.timeout = float(config.get("timeout", 5.0))
        self.sandbox_ttl = float(config.get("sandbox_ttl", 300))
        self.max_output_chars = int(config.get("max_output_chars", 4000))
        self.log_dir = config.get("log_dir")
        self.sandbox_env = dict(config.get("sandbox_env", {}))      # D12：比如 {"EXECD_API_GRACE_SHUTDOWN": "50ms"}
        self.resource = config.get("resource")                      # D13：比如 {"cpu": "1", "memory": "128Mi"}；None = SDK 默认 1 核 / 2Gi
        self.hooks = None                                           # D13：故障注入钩子，见 agentenv_bench/faults.py；None = 不注入
        self._inst = {}

    async def create(self, instance_id=None, **kwargs):
        iid = instance_id or str(uuid4())
        self._inst[iid] = {"sandbox": None, "record": None}
        return iid, ToolResponse()

    async def execute(self, instance_id, parameters, **kwargs):  # ★ 整个方法重写
        st = self._inst.setdefault(instance_id, {"sandbox": None, "record": None})
        agent_data = kwargs.get("agent_data")
        record = {"traj_request_id": getattr(agent_data, "request_id", None),
                  "instance_id": instance_id, "status": None, "exit_code": None, "error": None,
                  "sandbox_create_s": None, "run_s": None, "destroy_s": None, "retried": False}
        st["record"] = record
        try:
            code = parameters.get("code") if isinstance(parameters, dict) else None
            if not isinstance(code, str):
                record.update(status="bad_args", error="bad parameters")
                text = BAD_ARGS_TEXT
            else:
                text = await self._attempt(st, code, record)
                if record["status"] == "infra_error" and self.infra_retries > 0:   # 只有 infra_error 重试 1 次
                    first_error = record["error"]
                    await self._destroy(st)                      # 第一次的沙箱如果建出来了，先删掉
                    record.update(status=None, exit_code=None, error=None, retried=True, first_error=first_error,
                                  first_error_chain=record.pop("error_chain", None),
                                  first_error_where=record.pop("error_where", None),
                                  first_create_s=record["sandbox_create_s"])
                    text = await self._attempt(st, code, record)
        except Exception as e:                                   # 兜底：意料之外的错误也归 infra_error
            record.update(status="infra_error", error=f"tool: {e!r}"[:300])
            text = INFRA_TEXT

        if agent_data is not None:                               # 单测里可能没有 agent_data
            agent_data.extra_fields.setdefault("agentenv_tool_calls", []).append(record)
        return ToolResponse(text=text), 0.0, record

    async def _attempt(self, st, code, record):                  # ★ 新方法
        """建沙箱 + 执行一次。分类结果写进 record，返回要给模型看的文本"""
        t0 = time.monotonic()
        record["t_create0"] = time.time()                       # D13：墙钟时间戳，做时间线用
        try:
            if self.hooks is not None:
                await self.hooks.before_create()                 # 注入「创建失败」：在这里抛 SDK 异常
            st["sandbox"] = await self._new_sandbox()
            record["sandbox_id"] = st["sandbox"].id
        except Exception as e:                                   # 连不上 / 5xx / 起容器失败
            record.update(status="infra_error", error=f"create: {e!r}"[:300], **exc_info(e))
            return INFRA_TEXT
        finally:
            record["sandbox_create_s"] = round(time.monotonic() - t0, 3)
            record["t_create1"] = time.time()

        t0 = time.monotonic()
        record["t_run0"] = time.time()
        try:
            if self.hooks is not None:
                await self.hooks.before_run()                    # 注入「execd 变慢」：拿着沙箱多等几秒，算进 run_s
            ex = await st["sandbox"].commands.run(
                wrap_code(code), opts=RunCommandOpts(timeout=timedelta(seconds=self.timeout)))
        except Exception as e:                                   # execd 连不上、请求失败
            record.update(status="infra_error", error=f"run: {e!r}"[:300], **exc_info(e))
            return INFRA_TEXT
        finally:
            record["run_s"] = round(time.monotonic() - t0, 3)
            record["t_run1"] = time.time()

        rc = ex.exit_code
        record["exit_code"] = rc
        if rc == 0:
            record["status"] = "ok"
            return join_lines(ex.logs.stdout)[-self.max_output_chars:]
        if rc is not None and rc > 0:
            lines = join_lines(ex.logs.stderr).strip().splitlines()
            record.update(status="code_error", error=lines[-1][:200] if lines else f"exit code {rc}")
            return record["error"]
        if rc == -1:                                             # D13：被杀了，先看是不是 cgroup OOM killer
            n_oom = await self._oom_kills(st["sandbox"], record)
            if n_oom:                                            # 沙箱一次性使用，基线是 0；>0 就是这次被 OOM 杀
                limit = (self.resource or {}).get("memory", "2Gi")
                record.update(status="oom", error=f"oom_kill={n_oom} limit={limit}")
                return f"内存超限（>{limit}），进程被杀"
        if rc == -1 and record["run_s"] >= self.timeout:        # execd 到点杀掉：signal killed，exit=-1
            record.update(status="timeout", error=f">{self.timeout}s")
            return f"执行超时（>{self.timeout}s）"
        record.update(status="infra_error", error=f"exit {rc}: {ex.error!r}"[:300])   # 没到点就被杀，比如 OOM
        return INFRA_TEXT

    async def _oom_kills(self, sb, record):                      # D13：读沙箱 cgroup 的 oom_kill 计数
        """只在 exit=-1 时调用。读失败返回 None（按原规则走），耗时记到 oom_check_s"""
        t0 = time.monotonic()
        try:
            ex = await sb.commands.run("cat /sys/fs/cgroup/memory.events",
                                       opts=RunCommandOpts(timeout=timedelta(seconds=5)))
            n = parse_oom_kill(join_lines(ex.logs.stdout))
        except Exception as e:
            record["oom_check_error"] = f"{e!r}"[:200]
            n = None
        record.update(oom_kill=n, oom_check_s=round(time.monotonic() - t0, 3))
        return n

    async def _new_sandbox(self):                                # D13：拆出来，B 组子类改成从池子里取
        return await Sandbox.create(
            self.image, connection_config=self.conn,
            timeout=timedelta(seconds=self.sandbox_ttl),
            metadata={"owner": "agentenv"},
            env=self.sandbox_env or None,
            resource=self.resource,
        )

    async def _destroy(self, st):                                # ★ 新方法
        """删掉 st 里的沙箱，返回 (耗时, 错误)；没有沙箱就返回 (None, None)"""
        sb, st["sandbox"] = st["sandbox"], None
        if sb is None:
            return None, None
        t0 = time.monotonic()
        try:
            await sb.destroy()
            return round(time.monotonic() - t0, 3), None
        except Exception as e:
            return round(time.monotonic() - t0, 3), f"{e!r}"[:300]

    async def release(self, instance_id, **kwargs):              # ★ 改成调 _destroy + 写 jsonl
        st = self._inst.pop(instance_id, None)
        if st is None:
            return
        t_d0 = time.time()
        destroy_s, destroy_error = await self._destroy(st)       # 无条件销毁
        record = st["record"]
        if record is not None:
            record.update(destroy_s=destroy_s, destroy_error=destroy_error, t_destroy0=t_d0, t_destroy1=time.time())
            self._write_jsonl(record)

    def _write_jsonl(self, record):                              # ★ 和 D6 一样
        if not self.log_dir:
            return
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, f"calls-{os.getpid()}.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")