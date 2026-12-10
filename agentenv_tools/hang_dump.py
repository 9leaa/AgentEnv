"""On SIGUSR2, write every thread's stack and every asyncio task's stack to a file.

406 does not allow ptrace for normal users, so py-spy cannot look into a stalled verl worker (12-10: two
end-to-end runs stalled with agent loops "running" and the scheduler idle). run_e2e.sh's stall watch sends
SIGUSR2 to the agent loop workers before ending the run and keeps these files.
"""
import asyncio
import faulthandler
import os
import signal
import threading
import time

LOOPS = []  # event loops seen by note_loop(); the handler lists their tasks
STATUS = {"installed": False, "error": ""}


def directory():
    return os.getenv("AGENTENV_HANG_DIR", "/tmp")


def dump(signum=None, frame=None):
    path = os.path.join(directory(), f"agentenv-hang-{os.getpid()}.txt")
    with open(path, "a") as out:
        out.write(f"=== {time.strftime('%Y-%m-%dT%H:%M:%S')} pid {os.getpid()}\n")
        faulthandler.dump_traceback(file=out, all_threads=True)
        for loop in list(LOOPS):
            try:
                tasks = list(asyncio.all_tasks(loop))
            except RuntimeError as error:  # the set changed while we read it
                out.write(f"cannot list tasks: {error}\n")
                continue
            out.write(f"--- loop {id(loop):x}: {len(tasks)} tasks\n")
            for task in tasks:
                out.write(f"- {task.get_name()} done={task.done()}\n")
                task.print_stack(limit=30, file=out)
        out.flush()


def install():
    """Register the handler; only the main thread may, so this is tried at import and from note_loop()."""
    if STATUS["installed"]:
        return
    if threading.current_thread() is not threading.main_thread():
        STATUS["error"] = "not main thread"
        return
    try:
        signal.signal(signal.SIGUSR2, dump)
        STATUS["installed"] = True
    except (ValueError, OSError) as error:
        STATUS["error"] = repr(error)


def note_loop():
    """Call from async code: remembers the running loop so the handler can list its tasks."""
    loop = asyncio.get_running_loop()
    if loop not in LOOPS:
        LOOPS.append(loop)
        install()
        with open(os.path.join(directory(), f"agentenv-hang-{os.getpid()}.ready"), "w") as out:
            out.write(f"{STATUS}\n")


install()
