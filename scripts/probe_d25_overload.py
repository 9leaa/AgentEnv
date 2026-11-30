"""No-GPU overload probe (2026-11-25): burst of concurrent tool calls against a capacity-limited OpenSandbox server.

Mimics the training shape: 8 tool instances (one per AgentLoopWorker), `concurrency` trajectories spread over them,
each trajectory makes `calls` sequential run_python calls. No fault injection; any infra_error is natural overload.
Usage: PYTHONPATH=. python scripts/probe_d25_overload.py <domain> <direct|pool|layer> <concurrency> <tokens> <out.json>
"""
import asyncio
from collections import Counter
import json
from statistics import median
import sys
import time

import redis.asyncio as redis
import yaml
from verl.tools.schemas import OpenAIFunctionToolSchema

from agentenv_tools.d24_fault_loop import D24FaultTool, D24LayerFaultTool, D24PoolFaultTool

CLASSES = {"direct": D24FaultTool, "pool": D24PoolFaultTool, "layer": D24LayerFaultTool,
           "layer-all": D24LayerFaultTool, "layer-all-nopool": D24LayerFaultTool}   # 2026-11-26 variants
CODE = "import time\nt=time.time()\nprint(sum(i*i for i in range(200000)))"


async def main(domain, variant, concurrency, tokens, out, workers=8, calls=2):
    key = f"agentenv:d25:probe:{variant}:{concurrency}:{tokens}"
    base = yaml.safe_load(open("configs/tools/opensandbox_code_tool.yaml"))["tools"][0]
    tools = []
    for w in range(workers):
        cfg = dict(base["config"], domain=domain, log_dir=None, create_fail_rate=0.0, fault_seed=0, infra_retries=1)
        if variant != "direct":
            cfg.update(max_idle=2, warmup_concurrency=2, pool_name=f"agentenv-d25-probe-{w}")
        if variant.startswith("layer"):
            cfg.update(tokens=tokens, deadline=30.0, token_key=key)
        if variant.startswith("layer-all"):
            cfg.update(token_scope="all", use_pool=not variant.endswith("nopool"))
        tools.append(CLASSES[variant](cfg, OpenAIFunctionToolSchema.model_validate(base["tool_schema"])))

    records = []

    async def trajectory(i):
        tool = tools[i % workers]
        for _ in range(calls):
            iid, _ = await tool.create()
            try:
                _, _, rec = await tool.execute(iid, {"code": CODE})
            finally:
                await tool.release(iid)
            records.append(dict(rec))

    t0 = time.monotonic()
    await asyncio.gather(*(trajectory(i) for i in range(concurrency)))
    wall = time.monotonic() - t0
    for tool in tools:
        if variant in ("pool", "layer", "layer-all"):
            await tool.close()
        elif variant == "layer-all-nopool" and tool.tokens is not None:
            await tool.tokens.r.aclose()
    r = redis.from_url("redis://127.0.0.1:6390/0")
    await r.delete(key)
    await r.aclose()
    status = Counter(r["status"] for r in records)
    whole = [r["t_destroy1"] - r["t_create0"] for r in records if r.get("t_destroy1") and r.get("t_create0")]
    result = {"variant": variant, "concurrency": concurrency, "tokens": tokens, "calls": len(records),
              "status": dict(status), "infra_rate": (status["infra_error"] + status["backpressure"]) / len(records),
              "wall_s": wall, "call_s_p50": median(whole) if whole else None,
              "errors": Counter((r.get("error") or "")[:80] for r in records if r["status"] != "ok").most_common(3)}
    json.dump(result, open(out, "w"), indent=1)
    print(json.dumps(result))


if __name__ == "__main__":
    d, v, c, t, o = sys.argv[1:6]
    asyncio.run(main(d, v, int(c), int(t), o))
