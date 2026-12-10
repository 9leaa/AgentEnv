"""Write every thread's stack and every asyncio task's stack to a file when asked.

406 does not allow ptrace for normal users, so py-spy cannot look into a stalled verl worker (12-10: three
end-to-end runs stalled with agent loops "running" and the scheduler idle). A first version used a SIGUSR2
handler, but verl runs the tool off the main thread, where Python cannot install one (run A-s43: "not main
thread"). Now a daemon thread in each agent loop worker watches for the file DUMP in AGENTENV_HANG_DIR;
run_e2e.sh's stall watch creates it before ending a stalled run.
"""
import asyncio
import faulthandler
import os
import threading
import time

LOOPS = []  # event loops seen by note_loop(); a dump lists their tasks
STATE = {"thread": None, "dumped": 0.0}


def directory():
    return os.getenv("AGENTENV_HANG_DIR", "/tmp")


def dump(reason="DUMP file"):
    path = os.path.join(directory(), f"agentenv-hang-{os.getpid()}.txt")
    with open(path, "a") as out:
        out.write(f"=== {time.strftime('%Y-%m-%dT%H:%M:%S')} pid {os.getpid()} ({reason})\n")
        faulthandler.dump_traceback(file=out, all_threads=True)
        out.flush()
        for loop in list(LOOPS):
            try:
                tasks = list(asyncio.all_tasks(loop))  # read from another thread: good enough for a dump
            except RuntimeError as error:  # the set changed while we read it
                out.write(f"cannot list tasks: {error}\n")
                continue
            out.write(f"--- loop {id(loop):x}: {len(tasks)} tasks\n")
            for task in tasks:
                out.write(f"- {task.get_name()} done={task.done()}\n")
                try:
                    write_await_chain(task.get_coro(), out)
                except Exception as error:  # a task finishing under us
                    out.write(f"  (stack unavailable: {error!r})\n")
        out.flush()


def write_await_chain(coro, out, depth=0):
    """Task.print_stack shows only a task's outermost coroutine; follow cr_await (and async generators'
    ag_await) down to the innermost awaitable, one line per frame."""
    while coro is not None and depth < 60:
        frame = getattr(coro, "cr_frame", None) or getattr(coro, "ag_frame", None) or getattr(coro, "gi_frame", None)
        if frame is not None:
            out.write(f"  {frame.f_code.co_filename}:{frame.f_lineno} in {frame.f_code.co_name}\n")
        else:
            out.write(f"  <{type(coro).__name__}> {coro!r:.200}\n")
        coro = getattr(coro, "cr_await", None) or getattr(coro, "ag_await", None) or getattr(coro, "gi_yieldfrom", None)
        depth += 1


def watch(interval=5.0):
    trigger = os.path.join(directory(), "DUMP")
    while True:
        time.sleep(interval)
        try:
            requested = os.stat(trigger).st_mtime
        except FileNotFoundError:
            continue
        if requested > STATE["dumped"]:
            STATE["dumped"] = requested
            try:
                dump()
            except Exception:  # never take the worker down
                pass


def note_loop():
    """Call from async code: remembers the running loop and starts the watcher thread once per process."""
    loop = asyncio.get_running_loop()
    if loop not in LOOPS:
        LOOPS.append(loop)
    if STATE["thread"] is None:
        STATE["thread"] = threading.Thread(target=watch, name="agentenv-hang-dump", daemon=True)
        STATE["thread"].start()
        with open(os.path.join(directory(), f"agentenv-hang-{os.getpid()}.ready"), "w") as out:
            out.write("watching for DUMP\n")
