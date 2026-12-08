"""Hybrid recovery probe: pure journal replay vs filesystem snapshot + partial replay.

One backend, no scheduler: the point is the cost model. For a 20-turn trajectory it measures
  - each turn's execution time (the cost replay pays again),
  - how long the next call is blocked while OpenSandbox commits a snapshot (docker commit pauses),
  - recovery after turn k in {5, 10, 19}: pure replay of turns 1..k on a fresh sandbox, vs a sandbox
    created from the turn-5 snapshot + import/def/class statements of turns 1..5 + pickled data
    objects + replay of turns 6..k. Both must reproduce the original turn-k output.
Workloads: light (the chaos accumulator) and heavy (turn 1 writes and hashes a large file).

Usage: OPEN_SANDBOX_API_KEY=... python sched_hybrid_probe.py 127.0.0.1:18093 [--workload heavy]
"""

import argparse
import ast
import asyncio
from datetime import timedelta
import json
import os
import sys
import time

from code_interpreter import CodeInterpreter, SupportedLanguage
from opensandbox import Sandbox, SandboxManager
from opensandbox.config import ConnectionConfig

IMAGE = "opensandbox/code-interpreter:v1.1.0"
ENTRY = ["/opt/code-interpreter/code-interpreter.sh"]
SNAPSHOT_AT = 5
TURNS = 20

SAVE = """
import pickle, types
_keep = {}
for _n, _v in list(globals().items()):
    if _n.startswith('_') or _n in ('In', 'Out', 'exit', 'quit', 'get_ipython') or isinstance(_v, (types.ModuleType, types.FunctionType, type)):
        continue
    try:
        pickle.dumps(_v); _keep[_n] = _v
    except Exception:
        pass
open('/home/.agentenv-ckpt.pkl', 'wb').write(pickle.dumps(_keep))
print(len(_keep))
"""
LOAD = "import pickle\nglobals().update(pickle.loads(open('/home/.agentenv-ckpt.pkl', 'rb').read()))\nprint('loaded')"


def workload(kind):
    turns = []
    if kind == "heavy":
        turns.append("import hashlib, os\n"
                     "with open('/home/data.bin', 'wb') as f:\n"
                     "    for i in range(48):\n        f.write(hashlib.sha256(str(i).encode()).digest() * 350000)\n"
                     "digest = hashlib.sha256(open('/home/data.bin', 'rb').read()).hexdigest()\n"
                     "def mix(a, t): return (a * 31 + t + int(digest[:6], 16)) % 2**31\n"
                     "acc = 0\nprint(os.path.getsize('/home/data.bin'), digest[:12])")
        for t in range(2, TURNS + 1):
            turns.append(f"acc = mix(acc, {t})\nprint(acc)")
    else:
        turns.append("acc = 0\ndef mix(a, t): return (a * 31 + t) % 2**31\nacc = mix(acc, 1)\nprint(acc)")
        for t in range(2, TURNS + 1):
            turns.append(f"acc = mix(acc, {t})\nprint(acc)")
    return turns


def definitions(code):
    """Only the import / def / class statements of a turn (what pickle cannot carry)."""
    tree = ast.parse(code)
    keep = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef,
                                                            ast.AsyncFunctionDef, ast.ClassDef))]
    return ast.unparse(ast.Module(body=keep, type_ignores=[])) if keep else ""


ACK_TIMEOUTS = []  # seconds lost to each KernelAcknowledgmentTimeout, read back by the last line


class Box:
    def __init__(self, sandbox, interpreter, ctx):
        self.sandbox, self.interpreter, self.ctx = sandbox, interpreter, ctx

    @classmethod
    async def create(cls, common, snapshot_id=None):
        sandbox = await (Sandbox.create(None, snapshot_id=snapshot_id, **common) if snapshot_id
                         else Sandbox.create(IMAGE, **common))
        # One interpreter per sandbox: creating it per call adds the SDK's ~1 s readiness wait to every turn.
        interpreter = await CodeInterpreter.create(sandbox=sandbox)
        ctx = await interpreter.codes.create_context(SupportedLanguage.PYTHON)
        return cls(sandbox, interpreter, ctx)

    async def run(self, code):
        started = time.monotonic()
        print(f"{time.strftime('%H:%M:%S')} run {self.sandbox.id[:8]} {code[:40]!r}", file=sys.stderr, flush=True)
        async with asyncio.timeout(120):
            execution = await self.interpreter.codes.run(code, context=self.ctx)
        if execution.error and execution.error.name == "KernelAcknowledgmentTimeout":
            # execd lost the kernel's reply, but the code ran (scripts/sched_ack_probe.py: 5/5 cases).
            # Every turn ends with a side-effect-free print, so read the output back with it alone.
            ACK_TIMEOUTS.append(round(time.monotonic() - started, 2))
            execution = await self.interpreter.codes.run(code.splitlines()[-1], context=self.ctx)
        if execution.error:
            raise RuntimeError(f"{execution.error.name}: {execution.error.value}")
        return "".join(m.text for m in execution.logs.stdout).strip(), time.monotonic() - started


async def main(args):
    config = ConnectionConfig(domain=args.domain, api_key=os.getenv("OPEN_SANDBOX_API_KEY"), disable_metrics=True)
    common = dict(connection_config=config, entrypoint=ENTRY, metadata={"purpose": "agentenv-hybrid-probe"},
                  timeout=timedelta(minutes=30), ready_timeout=timedelta(seconds=180))
    manager = await SandboxManager.create(config)
    made, snapshot_id = [], None
    out = {"workload": args.workload}
    turns = workload(args.workload)
    try:
        t0 = time.monotonic()
        box = await Box.create(common)
        made.append(box.sandbox.id)
        out["create_s"] = round(time.monotonic() - t0, 2)
        outputs, turn_s = [], []
        for number, code in enumerate(turns, 1):
            if number == SNAPSHOT_AT + 1:
                # Snapshot right after turn 5 commits, then run turn 6 while the commit is in flight.
                saved, save_s = await box.run(SAVE)
                out["pickle_s"], out["pickled_names"] = round(save_s, 3), int(saved)
                t0 = time.monotonic()
                info = await box.sandbox.create_snapshot(name=f"agentenv-hybrid-{int(time.time())}")
                snapshot_id = info.id
                text, seconds = await box.run(code)
                out["turn_during_snapshot_s"] = round(seconds, 3)
                # Keep probing the live sandbox until the commit finishes: the slowest probe is how long
                # a normal call would be blocked while docker commit pauses the container.
                probes = []
                while (await manager.get_snapshot(snapshot_id)).status.state not in ("Ready", "Failed"):
                    probes.append(round((await box.run("print(1)"))[1], 3))
                    await asyncio.sleep(0.2)
                out["probes_during_snapshot_s"] = probes
                out["snapshot_s"] = round(time.monotonic() - t0, 2)
            else:
                text, seconds = await box.run(code)
            outputs.append(text)
            turn_s.append(round(seconds, 3))
        out["turn_s"] = turn_s
        defs = "\n".join(filter(None, (definitions(code) for code in turns[:SNAPSHOT_AT])))

        async def replay(k):
            fresh = await Box.create(common)
            made.append(fresh.sandbox.id)
            for code in turns[:k]:
                text, _ = await fresh.run(code)
            return text

        async def hybrid(k):
            restored = await Box.create(common, snapshot_id=snapshot_id)
            made.append(restored.sandbox.id)
            if defs:
                await restored.run(defs)
            await restored.run(LOAD)
            text, _ = await restored.run("print(acc)")  # the restored state itself, before any replay
            for code in turns[SNAPSHOT_AT:k]:
                text, _ = await restored.run(code)
            return text

        for k in (5, 10, 19):
            for name, recover in (("replay", replay), ("hybrid", hybrid)):
                row = out.setdefault(f"{name}_{k}", {"s": [], "exact": [], "errors": []})
                for _ in range(args.repeats):
                    t0 = time.monotonic()
                    try:
                        text = await recover(k)
                    except RuntimeError as error:  # e.g. KernelAcknowledgmentTimeout: keep it and go on
                        row["errors"].append(str(error)[:80])
                    else:
                        row["s"].append(round(time.monotonic() - t0, 2))
                        row["exact"].append(text == outputs[k - 1])
                    finally:
                        # One recovery sandbox at a time: kill it before the next measurement.
                        while made[1:]:
                            await manager.kill_sandbox(made.pop())
    finally:
        async with manager:
            for sandbox_id in made:
                try:
                    await manager.kill_sandbox(sandbox_id)
                except Exception as error:
                    out.setdefault("cleanup_errors", []).append(str(error))
            if snapshot_id:
                try:
                    await manager.delete_snapshot(snapshot_id)
                except Exception as error:
                    out.setdefault("cleanup_errors", []).append(str(error))
        out["ack_timeouts_s"] = ACK_TIMEOUTS
        print(json.dumps(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workload", choices=("light", "heavy"), default="light")
    asyncio.run(main(parser.parse_args()))
