import asyncio
import sys


import os
import signal
import time

INFRA_TEXT = "工具执行环境异常"
def kill_session(sid: int) -> None:
    """给会话sid中所有的进程都发Sigkill"""
    try:
        os.killpg(sid, signal.SIGKILL)
    except ProcessLookupError:
        pass

def scan_session(sid:int) -> list | None:
    """找出会话号等于sid的所有进程。"""
    if not os.path.isdir("/proc"):
        return None

    found = []
    for d in os.listdir("/proc"):
        #只看数字目录
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                stat = f.read()
        except OSError:
            continue
        # 从最后一个 ')' 后面切，防进程名里带空格或括号
        fields = stat.rsplit(")", 1)[1].split()
        if int(fields[3]) == sid:
            found.append((int(d), fields[0]))

    return found

async def _run_once(code: str, rec,  timeout: float = 2.0, max_output_chars: int = 4000) -> dict:
    
    
    t0 = time.monotonic()
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-c", code,
            stdout = asyncio.subprocess.PIPE,
            stderr = asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as e:
        rec.update(status="infra_error", error = f"spawn: {e}", text = INFRA_TEXT)
        return rec
    
    #会话号 = 子进程的pid
    rec["spawn_s"] = time.monotonic() - t0
    rec["sid"] = proc.pid

    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        #杀掉整个组，孙进程也不留
        kill_session(proc.pid)
        #回收子进程，不留僵尸进程
        await proc.wait()
        rec.update(status="timeout", exit_code=proc.returncode, error=f">{timeout}s", text=f"执行超时(>{timeout}s)")

        return 
        

    rc = proc.returncode
    rec["exit_code"] = rc

    if rc == 0:
        rec["status"] = "ok"
        rec["text"] = out.decode(errors="replace")[-max_output_chars:]
    elif rc > 0:
        lines = err.decode(errors="replace").strip().splitlines()
        rec["status"] = "code_error"
        rec["error"] = lines[-1][:200] if lines else f"exit code {rc}"
        rec["text"] = rec["error"]
    else:
        rec["status"] = "infra_error"
        rec["error"] = f"signal {-rc}"
        rec["text"] = INFRA_TEXT
    

async def _run_guarded(code, sem, timeout, max_output_chars) -> dict:
    rec = {"sid": None, "exit-codex": None, "error": None, "spawn_s": None}
    t_submit = time.monotonic()
    async with sem:
        t_start = time.monotonic()
        try:
            await _run_once(code, rec, timeout, max_output_chars)
        except Exception as e:
            if rec["sid"] is not None:
                kill_session(rec["sid"])
            rec.update(status="infra_error", error=f"internal:{e!r}", text=INFRA_TEXT)
        t_end = time.monotonic()

    rec["queue_s"] = t_start - t_submit
    rec["exec_s"] = t_end - t_start

    return rec

async def run_code(code, *, sem, timeout=2.0, max_output_chars=4000) -> dict:
    rec = await _run_guarded(code, sem, timeout, max_output_chars)
    rec["retried"] = False
    if rec["status"] == "infra_error":
        first_error = rec["error"]
        rec = await _run_guarded(code, sem, timeout, max_output_chars)
        rec["retried"] = True
        rec["first_error"] = first_error
    return rec



if __name__ == "__main__":
    async def main():
        sem = asyncio.Semaphore(2)
        cases = {
            "后台进程占着管道": "import subprocess; subprocess.Popen(['sleep', '300'])",
            "后台进程不占管道": "import subprocess; subprocess.Popen(['sleep', '300'], "
                                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)",
        }
        for name, code in cases.items():
            r = await run_code(code, sem=sem)
            before = scan_session(r["sid"])   # 跑完、还没 release 时
            kill_session(r["sid"])            # 相当于 release
            await asyncio.sleep(0.05)
            after = scan_session(r["sid"])
            print(name, r["status"], round(r["exec_s"], 2), "before:", before, "after:", after)
    asyncio.run(main())