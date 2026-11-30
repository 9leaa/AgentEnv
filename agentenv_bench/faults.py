"""故障注入层（D13）：包在工具外面，A/B/C 三组看到完全相同的故障。

四种故障：
- create_fail：建沙箱前直接抛 SandboxApiException(503)，模拟 server 5xx。默认只让第 1 次尝试失败（瞬时故障），
  工具自己的 infra 重试会成功；create_fail_attempts=2 时重试也失败，变成 infra_error。
- slow：拿到沙箱后、run 之前 sleep slow_s 秒（默认 3 s < 5 s 工具超时），模拟 execd 变慢；时间算进 run_s。
- oom：把这次调用的代码换成分配 oom_alloc_mb 的代码；整次运行的沙箱内存上限设成 memory_limit（见 sandbox_resource）。
- burst：随机挑 burst_frac 比例的轨迹，第一轮生成延迟统一改成 burst_at_s，到那一刻同时发起工具调用（并发冲高）。

用法：
    cfg = FaultConfig(enabled=True, seed=1, create_fail_rate=0.1, ...)
    sched2, plan = make_plan(sched, cfg)        # 调度表副本（burst 改了生成延迟）+ {(traj_id, turn): [kind, ...]}
    tool.hooks = HOOKS                          # A/B 组的 OpenSandboxCodeTool 实例挂上钩子
    call = wrap(call, plan, cfg)                # 外层：设当前调用的故障、换代码、记录 injected
钩子通过 ContextVar 拿到「当前这次调用要注入什么」：工具是在 wrap 所在的同一个 task 里被 await 的，所以能读到；
B 组池子的后台补货在别的 task 里，读到的是 None，不会被注入。
所有随机数只来自 cfg.seed，和调用顺序无关：同一份配置 + 同一份调度表，A/B 看到的故障位置完全一样。"""
import asyncio
import contextvars
import copy
import json
import random
from dataclasses import asdict, dataclass

from opensandbox.exceptions import SandboxApiException

KINDS = ("create_fail", "slow", "oom", "burst")


@dataclass
class FaultConfig:
    enabled: bool = False
    seed: int = 0
    create_fail_rate: float = 0.0
    create_fail_attempts: int = 1          # 每次被标记的调用，前几次 create 尝试失败
    slow_rate: float = 0.0
    slow_s: float = 3.0
    oom_rate: float = 0.0
    oom_alloc_mb: int = 512
    memory_limit: str = "256Mi"           # 只在 oom_rate > 0 时生效，作用于本次运行的所有沙箱
    burst_frac: float = 0.0
    burst_at_s: float = 8.0

    @classmethod
    def from_json(cls, path):
        return cls(**json.load(open(path)))

    def to_dict(self):
        return asdict(self)


def oom_code(mb):
    # 用 b"\x01" * n 真的写满内存；bytearray(n) 是零页，可能不会真正占用物理内存
    return f"x = b'\\x01' * ({mb} << 20); print(len(x))"


def sandbox_resource(cfg):
    """故障运行时所有沙箱的 resource；None = SDK 默认（1 核 / 2Gi）"""
    if cfg.enabled and cfg.oom_rate > 0:
        return {"cpu": "1", "memory": cfg.memory_limit}
    return None


def make_plan(sched, cfg):
    """返回 (调度表副本, plan)。plan[(traj_id, turn)] = 这次调用要注入的故障列表（可能同时有 burst 和别的）"""
    sched = copy.deepcopy(sched)
    plan = {}
    if not cfg.enabled:
        return sched, plan
    rng = random.Random(cfg.seed)
    # 1) 每次调用最多抽中一种「调用级」故障，按累计概率切分 [0,1)
    cuts = [("create_fail", cfg.create_fail_rate), ("slow", cfg.slow_rate), ("oom", cfg.oom_rate)]
    assert sum(r for _, r in cuts) <= 1.0
    for tr in sched:
        for tn in tr["turns"]:
            u, acc = rng.random(), 0.0
            for kind, r in cuts:
                acc += r
                if u < acc:
                    plan.setdefault((tr["traj_id"], tn["turn"]), []).append(kind)
                    break
    # 2) 轨迹级故障 burst：挑一批轨迹，第一轮生成延迟统一改成 burst_at_s
    n_burst = round(cfg.burst_frac * len(sched))
    for tr in rng.sample(sched, n_burst):
        tr["turns"][0]["gen_s"] = cfg.burst_at_s
        plan.setdefault((tr["traj_id"], 0), []).append("burst")
    return sched, plan


_CUR = contextvars.ContextVar("agentenv_fault", default=None)


class FaultHooks:
    """挂到 OpenSandboxCodeTool.hooks 上；工具在 create 前、run 前各调用一次"""
    def __init__(self, cfg):
        self.cfg = cfg

    async def before_create(self):
        st = _CUR.get()
        if st is not None and "create_fail" in st["kinds"] and st["create_failed"] < self.cfg.create_fail_attempts:
            st["create_failed"] += 1
            raise SandboxApiException(message="injected: create failed (503)", status_code=503)

    async def before_run(self):
        st = _CUR.get()
        if st is not None and "slow" in st["kinds"] and not st["slowed"]:
            st["slowed"] = True
            await asyncio.sleep(self.cfg.slow_s)


def wrap(call, plan, cfg):
    """外层封装：调用接口和被包的工具一样，返回的 record 多一个 injected 字段（None = 没注入）"""
    async def faulty(traj_id, turn, code, fault):
        kinds = plan.get((traj_id, turn), [])
        if "oom" in kinds:
            code = oom_code(cfg.oom_alloc_mb)
        tok = _CUR.set({"kinds": kinds, "create_failed": 0, "slowed": False})
        try:
            rec = await call(traj_id, turn, code, fault)
        finally:
            _CUR.reset(tok)
        rec["injected"] = kinds or None
        return rec
    for k, v in vars(call).items():               # 保留 call.tool 之类的属性（B 组的 start/close 要用）
        setattr(faulty, k, v)
    return faulty
