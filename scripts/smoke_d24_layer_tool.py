"""No-GPU wiring smoke for the D24 execution-layer arm (2026-11-25).

Instantiates D24FaultTool (direct) and D24LayerFaultTool (layer) exactly as run_d24_policy.sh would configure them,
fakes a training session the way D24FaultLoop does, and runs one clean call and one injected call through each.
Needs the SSD OpenSandbox server (127.0.0.1:18091) and agentenv-redis (6390). Uses only our own sandboxes/keys.
Usage: PYTHONPATH=. third_party/verl/.venv/bin/python scripts/smoke_d24_layer_tool.py
"""
import asyncio
import json
from pathlib import Path

import redis.asyncio as redis
import yaml
from verl.tools.schemas import OpenAIFunctionToolSchema

from agentenv_tools.d24_fault_loop import _SESSION, D24FaultTool, D24LayerFaultTool

ROOT = Path(__file__).resolve().parents[1]
KEY = "agentenv:d24:smoke-layer"


def tool_config(rate, layer):
    config = yaml.safe_load((ROOT / "configs/tools/opensandbox_code_tool.yaml").read_text())["tools"][0]
    config["config"].update(domain="127.0.0.1:18091", log_dir=None, create_fail_rate=rate, fault_seed=42,
                            infra_retries=1)
    if layer:
        config["config"].update(tokens=8, deadline=30.0, token_key=KEY, max_idle=2, warmup_concurrency=2,
                                pool_name="agentenv-d24-smoke")
    return config


async def one(tool, slot):
    session = {"step": 1, "index": 0, "slot": slot, "prompt": "smoke", "eligible": False, "injected": False,
               "create_opportunities": 0}
    token = _SESSION.set(session)
    try:
        iid, _ = await tool.create()
        try:
            response, _, record = await tool.execute(iid, {"code": "print(6*7)"})
        finally:
            await tool.release(iid)
    finally:
        _SESSION.reset(token)
    return response.text, dict(record), session


async def main():
    results = {}
    for name, cls, layer in (("direct", D24FaultTool, False), ("layer", D24LayerFaultTool, True)):
        for rate in (0.0, 1.0):
            cfg = tool_config(rate, layer)
            tool = cls(cfg["config"], OpenAIFunctionToolSchema.model_validate(cfg["tool_schema"]))
            text, rec, session = await one(tool, slot=0)
            results[f"{name}-rate{rate}"] = {
                "text": text, "status": rec["status"], "injected": rec.get("injected"),
                "retried": rec["retried"], "from_pool": rec.get("from_pool"), "token_wait_s": rec.get("token_wait_s"),
                "backoff_s": rec.get("backoff_s"), "session_injected": session["injected"],
            }
            if layer:
                await tool.close()
    r = redis.from_url("redis://127.0.0.1:6390/0")
    leftover = await r.zcard(KEY)
    await r.delete(KEY)
    await r.aclose()
    print(json.dumps(results, ensure_ascii=False, indent=1))
    print("token_key_leftover_before_delete", leftover)
    ok = results
    assert ok["direct-rate0.0"]["status"] == ok["layer-rate0.0"]["status"] == "ok"
    assert ok["direct-rate0.0"]["text"].strip() == ok["layer-rate0.0"]["text"].strip() == "42"
    for k in ("direct-rate1.0", "layer-rate1.0"):
        assert ok[k]["status"] == "infra_error" and ok[k]["injected"] == ["create_fail"] and ok[k]["retried"]
        assert ok[k]["session_injected"]
    assert ok["layer-rate0.0"]["token_wait_s"] is not None and ok["direct-rate0.0"]["token_wait_s"] is None
    assert ok["layer-rate1.0"]["backoff_s"] is not None and ok["direct-rate1.0"]["backoff_s"] is None
    assert leftover == 0
    print("SMOKE OK")


if __name__ == "__main__":
    asyncio.run(main())
