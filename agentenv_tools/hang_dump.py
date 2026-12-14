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
BEATS = {}  # id(loop) -> monotonic time of that loop's last heartbeat task tick
PINGS = {}  # id(loop) -> (sent, answered) monotonic times of the watcher's call_soon_threadsafe probe
HEARTBEAT_S = 30.0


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


async def beat(loop_id):
    """One line of proof every HEARTBEAT_S that this loop still runs its tasks and timers."""
    while True:
        BEATS[loop_id] = time.monotonic()
        await asyncio.sleep(HEARTBEAT_S)


def heartbeat_line():
    """Per loop: seconds since its heartbeat task last ran, whether the watcher's last call_soon_threadsafe
    probe was answered (and how late), is_running(), task count; then the thread count. A loop that has
    stopped shows a growing beat age and an unanswered probe; a loop merely waiting shows neither."""
    now = time.monotonic()
    parts = []
    for loop in list(LOOPS):
        key = id(loop)
        sent, answered = PINGS.get(key, (None, None))
        if sent is None:
            probe = "-"
        elif answered is None:
            probe = f"unanswered {now - sent:.0f}s"
        else:
            probe = f"lag {answered - sent:.3f}s"
        try:
            tasks = len(asyncio.all_tasks(loop))
        except RuntimeError:
            tasks = -1
        parts.append(f"loop {key:x} beat_age={now - BEATS.get(key, now):.0f}s probe={probe} "
                     f"running={loop.is_running()} tasks={tasks}")
        if answered is not None or sent is None:  # send the next probe
            PINGS[key] = (now, None)
            try:
                loop.call_soon_threadsafe(lambda k=key, t=now: PINGS.__setitem__(k, (t, time.monotonic())))
            except RuntimeError:  # loop closed
                PINGS[key] = (now, now)
    parts.append(f"threads={threading.active_count()}")
    return f"{time.strftime('%Y-%m-%dT%H:%M:%S')} " + " | ".join(parts)


def watch(interval=5.0):
    trigger = os.path.join(directory(), "DUMP")
    log = os.path.join(directory(), f"agentenv-heartbeat-{os.getpid()}.log")
    next_beat = 0.0
    stale_dumped = set()
    while True:
        time.sleep(interval)
        if time.monotonic() >= next_beat:
            next_beat = time.monotonic() + HEARTBEAT_S
            try:
                with open(log, "a") as out:
                    out.write(heartbeat_line() + "\n")
                for loop in list(LOOPS):  # one full dump the first time a loop goes 4 beats without ticking
                    key = id(loop)
                    if time.monotonic() - BEATS.get(key, time.monotonic()) > 4 * HEARTBEAT_S and key not in stale_dumped:
                        stale_dumped.add(key)
                        dump(reason=f"loop {key:x} heartbeat stale")
            except Exception:  # never take the worker down
                pass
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
        BEATS[id(loop)] = time.monotonic()
        loop.create_task(beat(id(loop)), name="agentenv-heartbeat")
    if STATE["thread"] is None:
        STATE["thread"] = threading.Thread(target=watch, name="agentenv-hang-dump", daemon=True)
        STATE["thread"].start()
        with open(os.path.join(directory(), f"agentenv-hang-{os.getpid()}.ready"), "w") as out:
            out.write("watching for DUMP\n")
