"""Step-triggered fault injection for the end-to-end run (docs/2026-12-09-端到端方案.md §7).

Follows the verl training log; verl prints 'step:N - ...' once step N is done, so a fault planned for step K
fires as soon as step K-1 is logged, i.e. while step K's rollout is running. Each fault fires once and is
written to EVENTS as JSON lines with wall-clock times (start, back) so the analysis can line them up with
the scheduler log.

Usage: python faults.py LOG EVENTS PLAN    PLAN like '6:g1_down:60,12:kill_runc_worker:0,18:redis_restart:0'
Actions (run from ~/AgentEnv on 406):
  g1_down:S / k1_down:S   stop that OpenSandbox server (and its runtime's sandboxes) for S s, then start it
  kill_runc_worker:S      SIGKILL the runc worker process; its supervisor loop restarts it after S s
  redis_restart:S         SIGKILL the run's own Redis container and start it again (AOF everysec)
"""
import json
import os
import re
import subprocess
import sys
import time

STEP = re.compile(r"step:(\d+) - ")


def shell(command):
    done = subprocess.run(command, shell=True, capture_output=True, text=True, cwd=os.path.expanduser("~/AgentEnv"))
    return done.returncode, (done.stdout + done.stderr)[-400:]


def act(action, seconds, env):
    if action in ("g1_down", "k1_down"):
        backend = action.split("_")[0]
        _, out1 = shell(f"bash scripts/pools/osb.sh stop {backend}")
        time.sleep(seconds)
        return shell(f"bash scripts/pools/osb.sh start {backend}")[0], out1
    if action == "kill_runc_worker":
        code, out = shell(f"pkill -KILL -f -- '--name {env['E2E_RUNC_WORKER']}'")
        time.sleep(seconds)
        return code, out
    if action == "redis_restart":
        docker = "docker --host unix:///var/run/docker.sock"
        shell(f"{docker} kill --signal KILL {env['E2E_REDIS']}")
        time.sleep(seconds)
        code, out = shell(f"{docker} start {env['E2E_REDIS']}")
        for _ in range(60):
            if shell(f"{docker} exec {env['E2E_REDIS']} redis-cli ping")[1].strip() == "PONG":
                break
            time.sleep(0.5)
        return code, out
    raise ValueError(f"unknown action {action}")


def main(log, events, plan):
    pending = sorted((int(step), action, float(seconds))
                     for step, action, seconds in (item.split(":") for item in plan.split(",") if item))
    done_step, offset = 0, 0
    with open(events, "a") as sink:
        while pending:
            if os.path.exists(log):
                with open(log, errors="replace") as source:
                    source.seek(offset)
                    chunk = source.read()
                    offset = source.tell()
                for match in STEP.finditer(chunk):
                    done_step = max(done_step, int(match[1]))
            while pending and done_step >= pending[0][0] - 1:
                step, action, seconds = pending.pop(0)
                started = time.time()
                code, output = act(action, seconds, os.environ)
                sink.write(json.dumps({"step": step, "action": action, "seconds": seconds, "after_step": done_step,
                                       "start": started, "back": time.time(), "exit": code,
                                       "output": output.strip()}) + "\n")
                sink.flush()
            if os.path.exists(os.path.join(os.path.dirname(events), "STOP")):
                break
            time.sleep(1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
