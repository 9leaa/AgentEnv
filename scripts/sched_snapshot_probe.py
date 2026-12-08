"""Measure OpenSandbox filesystem snapshots for scheduler recovery.

Creates a sandbox, builds state in memory and on disk (a large file, variables), tries to pickle
the session globals with dill / cloudpickle / pickle, snapshots the sandbox, creates a new sandbox
from the snapshot, and checks what came back. Deletes both sandboxes and the snapshot.

Usage: OPEN_SANDBOX_API_KEY=... python sched_snapshot_probe.py 127.0.0.1:18093 [--file-mb 50]
"""

import argparse
import asyncio
from datetime import timedelta
import json
import os
import time

from code_interpreter import CodeInterpreter, SupportedLanguage
from opensandbox import Sandbox, SandboxManager
from opensandbox.config import ConnectionConfig

IMAGE = "opensandbox/code-interpreter:v1.1.0"
ENTRY = ["/opt/code-interpreter/code-interpreter.sh"]

BUILD = """
import os, random, json
rng = random.Random(7)
table = {i: rng.random() for i in range(200000)}
def score(k): return round(table[k] * 1000)
gen = (i for i in range(3))
handle = open('/tmp/handle.txt', 'w')
with open('/home/blob.bin', 'wb') as f: f.write(os.urandom({mb} * 1024 * 1024))
os.makedirs('/home/work', exist_ok=True)
open('/home/work/notes.txt', 'w').write('persisted')
print(score(12345), os.path.getsize('/home/blob.bin'))
"""

PICKLE = """
import importlib, pickle, types, time
names = [n for n in list(globals()) if not n.startswith('_') and n not in ('In', 'Out', 'exit', 'quit', 'get_ipython')]
report = {}
for lib in ('dill', 'cloudpickle', 'pickle'):
    try:
        mod = importlib.import_module(lib)
    except ImportError:
        report[lib] = 'missing'; continue
    ok, bad = {}, []
    for n in names:
        v = globals()[n]
        if isinstance(v, types.ModuleType):
            continue
        try:
            mod.dumps(v); ok[n] = v
        except Exception as e:
            bad.append(f'{n}:{type(e).__name__}')
    t0 = time.monotonic()
    data = mod.dumps(ok)
    open(f'/home/globals.{lib}', 'wb').write(data)
    report[lib] = {'saved': sorted(ok), 'failed': bad, 'bytes': len(data), 'seconds': round(time.monotonic() - t0, 3)}
print(json.dumps(report))
"""

CHECK = """
import os, json, importlib
out = {'blob': os.path.exists('/home/blob.bin') and os.path.getsize('/home/blob.bin'),
       'notes': open('/home/work/notes.txt').read() if os.path.exists('/home/work/notes.txt') else None,
       'table_in_memory': 'table' in globals()}
lib = next((l for l in ('dill', 'cloudpickle', 'pickle') if os.path.exists(f'/home/globals.{l}')
            and importlib.util.find_spec(l)), None)
if lib:
    mod = importlib.import_module(lib)
    try:
        globals().update(mod.loads(open(f'/home/globals.{lib}', 'rb').read()))
        out['restored_with'] = lib
    except Exception as e:
        out['load_error'] = f'{type(e).__name__}: {e}'
        # Data objects survive; drop the session function and reload the rest.
        import pickle as _p, io
        class Skip(_p.Unpickler):
            def find_class(self, module, name):
                return (lambda *a, **k: None) if module == '__main__' else super().find_class(module, name)
        globals().update(Skip(io.BytesIO(open(f'/home/globals.{lib}', 'rb').read())).load())
        out['restored_without_functions'] = True
    out['table_after_load'] = len(table) if 'table' in globals() else None
print(json.dumps(out))
"""


async def run(sandbox, ctx, code):
    async with await CodeInterpreter.create(sandbox=sandbox) as interpreter:
        execution = await interpreter.codes.run(code, context=ctx)
    text = "".join(m.text for m in execution.logs.stdout).strip()
    return text, execution.error


async def session(sandbox):
    async with await CodeInterpreter.create(sandbox=sandbox) as interpreter:
        return await interpreter.codes.create_context(SupportedLanguage.PYTHON)


async def main(args):
    config = ConnectionConfig(domain=args.domain, api_key=os.getenv("OPEN_SANDBOX_API_KEY"), disable_metrics=True)
    common = dict(connection_config=config, entrypoint=ENTRY, metadata={"purpose": "agentenv-snapshot-probe"},
                  timeout=timedelta(minutes=20), ready_timeout=timedelta(seconds=180))
    result, made, snapshot_id = {}, [], None
    manager = await SandboxManager.create(config)
    try:
        t0 = time.monotonic()
        src = await Sandbox.create(IMAGE, **common)
        made.append(src.id)
        result["create_s"] = round(time.monotonic() - t0, 2)
        ctx = await session(src)
        t0 = time.monotonic()
        result["build"] = await run(src, ctx, BUILD.replace("{mb}", str(args.file_mb)))
        result["build_s"] = round(time.monotonic() - t0, 2)
        text, error = await run(src, ctx, PICKLE)
        result["pickle"] = json.loads(text) if text else str(error)
        t0 = time.monotonic()
        info = await src.create_snapshot(name=f"agentenv-probe-{int(time.time())}")
        snapshot_id = info.id
        result["snapshot_call_s"] = round(time.monotonic() - t0, 2)
        while True:  # Docker snapshots are asynchronous
            info = await manager.get_snapshot(snapshot_id)
            state = getattr(info.status, "state", None) or str(info.status)
            if str(state).lower() in ("ready", "succeeded", "failed", "error"):
                break
            if time.monotonic() - t0 > 600:
                break
            await asyncio.sleep(0.5)
        result["snapshot_ready_s"] = round(time.monotonic() - t0, 2)
        result["snapshot_info"] = json.loads(info.model_dump_json())
        if args.docker_host:
            proc = await asyncio.create_subprocess_exec(
                "docker", "--host", args.docker_host, "images", "--format", "{{.Repository}}:{{.Tag}} {{.Size}}",
                stdout=asyncio.subprocess.PIPE)
            listing = (await proc.communicate())[0].decode()
            result["snapshot_images"] = [line for line in listing.splitlines() if snapshot_id in line]
        t0 = time.monotonic()
        dst = await Sandbox.create(None, snapshot_id=snapshot_id, **common)
        made.append(dst.id)
        result["restore_create_s"] = round(time.monotonic() - t0, 2)
        ctx2 = await session(dst)
        text, error = await run(dst, ctx2, CHECK)
        result["restored"] = json.loads(text) if text else str(error)
    finally:
        async with manager:
            for sandbox_id in made:
                try:
                    await manager.kill_sandbox(sandbox_id)
                except Exception as error:
                    result.setdefault("cleanup_errors", []).append(f"{sandbox_id}: {error}")
            if snapshot_id and not args.keep_snapshot:
                try:
                    await manager.delete_snapshot(snapshot_id)
                except Exception as error:
                    result.setdefault("cleanup_errors", []).append(f"snapshot {snapshot_id}: {error}")
        print(json.dumps(result, default=str, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("--file-mb", type=int, default=50)
    parser.add_argument("--keep-snapshot", action="store_true")
    parser.add_argument("--docker-host", help="backend dockerd socket, to report the snapshot image size")
    asyncio.run(main(parser.parse_args()))
