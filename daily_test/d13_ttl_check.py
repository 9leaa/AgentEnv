"""D13 补实验 P3c：核对 OSB 的 TTL 回收。建 2 个 TTL=60 s 的沙箱，不 destroy，看它们何时被 kill。
输出每个沙箱的 id、容器标签里的 expires-at，以及从 docker 里消失的时间。
用法：source .env.osb; PYTHONPATH=. third_party/verl/.venv/bin/python daily_test/d13_ttl_check.py 127.0.0.1:18091"""
import asyncio, json, os, subprocess, sys, time
from datetime import timedelta, datetime
from opensandbox import Sandbox
from opensandbox.config import ConnectionConfig

DH = dict(os.environ, DOCKER_HOST="unix:///run/user/%d/docker.sock" % os.getuid())


def label(sid):
    out = subprocess.run(["docker", "ps", "-a", "--filter", f"label=opensandbox.io/id={sid}",
                          "--format", '{{.Label "opensandbox.io/expires-at"}}'], capture_output=True, text=True, env=DH).stdout
    return out.strip() or None


async def main():
    domain = sys.argv[1]
    sbs = []
    for _ in range(2):
        t0 = time.time()
        sb = await Sandbox.create("python:3.12-slim", connection_config=ConnectionConfig(domain=domain, protocol="http"),
                                  timeout=timedelta(seconds=60), metadata={"owner": "agentenv"})
        sbs.append({"id": sb.id, "t_request": t0, "t_created": time.time(), "expires_at_label": label(sb.id)})
    deadline = time.time() + 180
    while time.time() < deadline and any("t_gone" not in s for s in sbs):
        for s in sbs:
            if "t_gone" not in s and label(s["id"]) is None:
                s["t_gone"] = time.time()
        await asyncio.sleep(1)
    for s in sbs:
        if s.get("expires_at_label"):
            exp = datetime.fromisoformat(s["expires_at_label"]).timestamp()
            s["expires_at_minus_request_s"] = round(exp - s["t_request"], 2)
            if "t_gone" in s:
                s["gone_minus_expires_s"] = round(s["t_gone"] - exp, 2)
        print(json.dumps(s))

asyncio.run(main())
