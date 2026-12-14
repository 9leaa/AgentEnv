"""Reproduce the six single-host scheduler faults on 406's dedicated services."""

import argparse
import asyncio
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
import json
import logging
from math import ceil
import os
from pathlib import Path
from statistics import median
import sys
import time
import traceback
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from redis.asyncio import Redis
from redis.asyncio.sentinel import Sentinel
from redis.exceptions import RedisError

from agentenv_layer.tokens import GlobalTokens

from agentenv_sched.client import Call, Client, now_ms
from agentenv_sched.controller import HealthMonitor, MasterWatch, Reclaimer, SparePool
from agentenv_sched.keys import Keys
from agentenv_sched.queue import GROUP, Queue
from agentenv_sched.recovery import Recovery
from agentenv_sched.ring import HashRing
from agentenv_sched.sandbox import Sandboxes
from agentenv_sched.sessions import Sessions
from agentenv_sched.slots import set_cooldown
from agentenv_sched.worker import Worker, ensure_group

DOMAINS = {"1": "127.0.0.1:18091", "2": "127.0.0.1:18093", "3": "127.0.0.1:18094"}
REDIS_CONTAINER = "agentenv-sched-redis-s8"
BASE = Path(__file__).resolve().parents[1]
BACKENDS = BASE / "scripts/sched_backends.sh"
FINAL = 0
for _turn in range(1, 7):
    FINAL = (FINAL * 31 + _turn) % 2**31


class Tally(logging.Handler):
    """Count scheduler warnings by exception name and recoveries by reason; echo warnings to stderr."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.pending = Counter()
        self.recovered = Counter()
        self.stale_commits = 0
        self.interrupted = Counter()   # backend:phase that ended interrupted (timing logger)
        self.code_run_ms = {}          # backend -> code_run elapsed ms of completed runs
        self.token_wait_ms = {}        # backend -> time each call waited for a backend token
        self.on_spare = self.read_back = self.retried_in_place = 0

    def emit(self, record):
        if record.msg.startswith("Call %s remains pending after %s"):
            self.pending[record.args[1]] += 1
        elif record.msg.startswith("call=%s backend=%s phase=%s event=%s elapsed_ms"):
            _, backend, name, outcome, elapsed = record.args
            if outcome == "interrupted":
                self.interrupted[f"{backend}:{name}"] += 1
            elif name == "code_run":
                self.code_run_ms.setdefault(backend, []).append(elapsed)
            elif name == "token_wait":
                self.token_wait_ms.setdefault(backend, []).append(elapsed)
        elif record.msg.startswith("Rejected stale commit for %s"):
            self.stale_commits += 1
        elif record.msg.startswith("Recovered %s from %s onto %s as %s (%s)"):
            self.recovered[f"{record.args[1]}->{record.args[2]}:{record.args[3]}:{record.args[4]}"] += 1
            self.on_spare += bool(record.args[5:] and record.args[5])
        elif record.msg.startswith("Call %s: %s, result read back"):
            self.read_back += 1
        elif record.msg.startswith("Call %s: %s and the kernel has no record"):
            self.retried_in_place += 1
        if record.levelno >= logging.WARNING:
            print(record.getMessage(), file=sys.stderr, flush=True)


TALLY = Tally()
for _name in ("agentenv_sched.worker", "agentenv_sched.recovery", "agentenv_sched.timing", "agentenv_sched.sandbox"):
    logging.getLogger(_name).addHandler(TALLY)
    logging.getLogger(_name).setLevel(logging.INFO)


async def command(*args):
    process = await asyncio.create_subprocess_exec(*args, cwd=BASE)
    if await process.wait():
        raise RuntimeError(f"command failed: {args}")


async def eventual(check, timeout=75):
    async with asyncio.timeout(timeout):
        while not (answer := await check()):
            await asyncio.sleep(0.2)
        return answer


@asynccontextmanager
async def background(*coroutines):
    tasks = [asyncio.create_task(coro) for coro in coroutines]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        errors = [result for result in results if isinstance(result, Exception)]
        if errors:
            raise ExceptionGroup("scheduler background tasks failed", errors)


class Trial:
    def __init__(self, args, redis, waiter, toxics, prefix):
        self.args = args
        self.redis = redis
        self.toxics = toxics
        self.keys = Keys(prefix)
        self.sandboxes = Sandboxes(DOMAINS, os.getenv("OPEN_SANDBOX_API_KEY"), prefix.split(":")[-1])
        self.sessions = Sessions(redis, self.keys, HashRing(DOMAINS))
        self.monitor = HealthMonitor(self.sessions, self.sandboxes)
        self.client = Client(redis, waiter, self.keys, backlog_limit=max(32, self.args.trajectories))
        self.expected = {}
        self.outputs = []
        self.turn_wall_s = []  # [turn, seconds until every trajectory finished it]
        self.lost = []         # M_E4: results lost or wrong after a Redis failover
        self.broken = set()    # trajectories that stopped after such a loss
        self.wait_short = 0    # commits whose WAIT saw fewer replicas than requested
        # Per-backend tokens (--token-limit). inflight counts executions this process really has running
        # on each backend, so it still sees an over-issue that a failover hides from the token set.
        self.tokens = {backend: GlobalTokens(redis, self.keys.tokens(backend), int(limit))
                       for backend, limit in (item.split("=", 1) for item in args.token_limit)}
        self.spares = SparePool(self.sessions, self.sandboxes, size=args.spares) if args.spares else None
        self.recovery = Recovery(self.sessions, self.sandboxes, execution_timeout=8, tokens=self.tokens,
                                 spares=self.spares)
        self.inflight, self.inflight_peak = Counter(), Counter()
        self.started = time.monotonic()
        run = self.sandboxes.run

        async def counted(backend, *rest):
            self.inflight[backend] += 1
            self.inflight_peak[backend] = max(self.inflight_peak[backend], self.inflight[backend])
            try:
                return await run(backend, *rest)
            finally:
                self.inflight[backend] -= 1
        self.sandboxes.run = counted

    def workers(self, tag):
        names = [chr(ord("a") + index) for index in range(self.args.workers)]
        return [*(self.worker(name).run() for name in names),
                Reclaimer(self.worker(tag), idle_ms=self.args.reclaim_idle_ms,
                          concurrency=self.args.reclaim_concurrency).run()]

    def worker(self, name):
        worker = Worker(self.redis, self.keys, self.sessions, self.sandboxes, name, recovery=self.recovery,
                        tokens=self.tokens, fast_retry=self.args.fast_retry)
        if self.args.wait_replicas:
            queue, trial = worker.queue, self

            async def commit(call, message, owner, result, *, journal="", dead_letter="", blocked=""):
                # WAIT counts the writes of its own connection, so commit and WAIT share one.
                async with trial.redis.client() as conn:
                    done = await queue.commit_script(
                        keys=[*queue.claim_keys(call), queue.keys.wait(call.call_id),
                              queue.keys.journal(call.traj_id), queue.keys.dlq],
                        args=[GROUP, message, owner, call.turn, json.dumps(result), journal, dead_letter, blocked],
                        client=conn)
                    if done:
                        acked = await conn.execute_command("WAIT", trial.args.wait_replicas, trial.args.wait_timeout_ms)
                        trial.wait_short += int(acked) < trial.args.wait_replicas
                    return done
            queue.commit = commit
        return worker

    def call(self, traj, turn):
        hold = f"import time; time.sleep({self.args.exec_sleep})\n" if self.args.exec_sleep else ""
        if self.args.exec_work:  # CPU-bound turn: a fixed amount of work, slower on a crowded backend
            hold += f"for _ in range({self.args.exec_work}): pass\n"
        code = ("acc = 0\n" if turn == 1 else "") + hold + f"acc = (acc * 31 + {turn}) % 2**31\nprint(acc)"
        return Call(traj, turn, code, now_ms() + 120_000, expect_stdout=True)

    async def turn(self, traj, number):
        if traj in self.broken:
            return None
        started = time.monotonic()
        res = await self.client.submit(self.call(traj, number))
        expected = (self.expected.get(traj, 0) * 31 + number) % 2**31
        if res.get("stdout", "").strip() != str(expected) or res["status"] != "ok":
            if self.args.tolerate_loss:
                self.lost.append({"traj": traj, "turn": number, "status": res.get("status"),
                                  "wrong_value": res.get("status") == "ok", "at_ms": now_ms()})
                self.broken.add(traj)
                return res
            raise RuntimeError(f"{traj}:{number} expected {expected}: {res}")
        self.expected[traj] = expected
        self.outputs.append((traj, number, res.get("recovered"), round(time.monotonic() - started, 3)))
        return res

    async def all_turns(self, trajectories, number):
        started = time.monotonic()
        async with asyncio.TaskGroup() as tasks:
            for traj in trajectories:
                tasks.create_task(self.turn(traj, number))
        self.turn_wall_s.append([number, round(time.monotonic() - started, 2)])

    async def health(self, backend, expected):
        return (await self.redis.get(self.keys.health(backend))) == expected

    async def close(self, trajectories):
        for traj in trajectories:
            await self.sessions.transition(traj, "close")
        if self.spares:
            await self.spares.drain()
        await self.monitor.collect()
        remaining = await self.redis.hgetall(self.keys.orphans)
        if remaining:
            raise RuntimeError(f"sandboxes need cleanup: {remaining}")
        owned = [key async for key in self.redis.scan_iter(match=f"{self.keys.prefix}:*")]
        if owned:
            await self.redis.unlink(*owned)

    async def proxy(self, name, address, upstream):
        answer = await self.toxics.post("/proxies", json={"name": name, "listen": address, "upstream": upstream})
        answer.raise_for_status()

    async def crash_worker(self, traj):
        proc = await asyncio.create_subprocess_exec(
            sys.executable, __file__, "--redis-url", self.args.redis_url,
            "--child", self.keys.prefix, "--crash-phase", self.args.crash_phase,
            *(f"--extra-domain={item}" for item in self.args.extra_domain),
        )
        try:
            # No other worker runs at this point, so the child receives turn 4.
            async with asyncio.TaskGroup() as tasks:
                target = tasks.create_task(self.turn(traj, 4))
                await eventual(lambda: self.redis.get(f"{self.keys.prefix}:crash-ready"))
                proc.kill()
                await proc.wait()
                async with background(Reclaimer(self.worker("reclaim")).run()):
                    await target
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def stale_commit(self, traj):
        name = "sched-s8-redis-link"
        upstream = urlsplit(self.args.redis_url).netloc
        await self.proxy(name, "127.0.0.1:16393", upstream)
        async with Redis.from_url("redis://127.0.0.1:16393/0", decode_responses=True,
                                  socket_connect_timeout=1, socket_timeout=1) as isolated:
            old = Queue(isolated, self.keys)
            call = self.call(traj, 4)
            await old.submit(call, 32)
            received = await isolated.xreadgroup(GROUP, "partition-old", {self.keys.calls: ">"}, count=1)
            message, _ = received[0][1][0]
            await old.claim(call, message, "partition-owner", 60_000)
            session = await self.sessions.get(traj)
            assert await old.own(call, "partition-owner", "begin", session["epoch"])
            async with asyncio.timeout(12):
                result = await self.sandboxes.run(session["backend"], session["sandbox_id"], session["ctx_id"],
                                                  call.code, call.call_id, session["endpoint"])
            assert result["stdout"].strip() == str((self.expected[traj] * 31 + 4) % 2**31)
            async def enable(state):
                answer = await self.toxics.post(f"/proxies/{name}", json={"enabled": state})
                answer.raise_for_status()
            try:
                await enable(False)
                try:
                    async with asyncio.timeout(2):
                        await isolated.ping()
                except (RedisError, TimeoutError):
                    pass
                else:
                    raise RuntimeError("Redis partition was not observed")
                assert await self.sessions.transition(traj, "fence", session["epoch"])
                await enable(True)
                assert await isolated.get(self.keys.inflight(call.call_id)) == "partition-owner"
                assert not await old.commit(call, message, "partition-owner", {"status": "ok"})
                assert (await self.redis.xpending(self.keys.calls, GROUP))["pending"] == 1
                await self.redis.pexpire(self.keys.inflight(call.call_id), 1)
                async with background(Reclaimer(self.worker("reclaim")).run()):
                    await self.turn(traj, 4)
            finally:
                await self.toxics.delete(f"/proxies/{name}")

    @asynccontextmanager
    async def latency(self, traj):
        name = "sched-s8-execd-latency"
        session = await self.sessions.get(traj)
        original = session["endpoint"]
        endpoint = json.loads(original)
        _, _, suffix = endpoint["endpoint"].partition("/")
        await self.proxy(name, "127.0.0.1:18476", endpoint["endpoint"].split("/", 1)[0])
        try:
            response = await self.toxics.post(f"/proxies/{name}/toxics", json={
                "name": "delay", "type": "latency", "stream": "downstream", "attributes": {"latency": 500},
            })
            response.raise_for_status()
            endpoint["endpoint"] = f"127.0.0.1:18476/{suffix}"
            await self.redis.hset(self.keys.session(traj), "endpoint", json.dumps(endpoint))
            yield
        finally:
            await self.redis.hset(self.keys.session(traj), "endpoint", original)
            await self.toxics.delete(f"/proxies/{name}")

    async def redis_restart(self):
        before = dict(self.expected)
        await asyncio.sleep(1.1)
        probe = f"{self.keys.prefix}:aof-probe"
        for number in range(20):
            await self.redis.sadd(probe, number)
        docker = ("docker", "--host", "unix:///var/run/docker.sock")
        await command(*docker, "kill", "--signal", "KILL", REDIS_CONTAINER)
        await command(*docker, "start", REDIS_CONTAINER)
        async def ping():
            try:
                return await self.redis.ping()
            except RedisError:
                return False
        await eventual(ping)
        return {"probe_writes": 20, "probe_survived": await self.redis.scard(probe), "trajectories_before": len(before)}

    async def shell(self, command_line):
        process = await asyncio.create_subprocess_shell(command_line, cwd=BASE, stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.STDOUT)
        output, _ = await process.communicate()
        if process.returncode:
            raise RuntimeError(f"command failed ({process.returncode}): {command_line}: {output.decode()}")
        return output.decode().strip()

    async def machine_fault(self, trajectories, victims, initial_sessions):
        """Run turns 4-6 for every trajectory and fire --fault-cmd --fault-at seconds into that load."""
        fault = self.args.fault_backend
        events, epochs = [], {"rollbacks": 0, "samples": 0}
        watchers = [asyncio.create_task(self.watch_epochs(trajectories, epochs))]
        token_stats = {}
        if self.tokens:
            watchers.append(asyncio.create_task(self.watch_tokens(token_stats)))
        if self.args.sentinel:
            watchers.append(asyncio.create_task(self.watch_sentinel(events)))
        load = asyncio.create_task(self.later_turns(trajectories))
        try:
            await asyncio.sleep(self.args.fault_at)
            fired_ms = self.fault_fired_ms = now_ms()
            if self.args.drop_token_writes_ms and self.tokens:
                watchers.append(asyncio.create_task(self.drop_token_writes(events, fired_ms, token_stats)))
            output = await self.shell(self.args.fault_cmd)
            await load
        finally:
            for task in (load, *watchers):
                if not task.done():
                    task.cancel()
            await asyncio.gather(load, *watchers, return_exceptions=True)
        if self.args.sentinel:
            switch = [at for at, channel, _ in events if channel == "+switch-master"]
            return {"fault_fired_ms": fired_ms, "fault_output": output,
                    "switch_window_ms": switch[0] - fired_ms if switch else None,
                    "sentinel_events": [(at - fired_ms, channel, data) for at, channel, data in events],
                    "epoch_rollbacks": epochs["rollbacks"], "epoch_samples": epochs["samples"],
                    "lost_results": len([row for row in self.lost if not row["wrong_value"]]),
                    "wrong_values": len([row for row in self.lost if row["wrong_value"]]),
                    "lost_detail": self.lost, "broken_trajectories": len(self.broken), "wait_short": self.wait_short,
                    **self.token_report(token_stats)}
        migrated = exact = divergent = same = 0
        reasons = Counter()
        recovery_ms = []
        fault_to_restore_ms = []
        for traj in victims:
            before, after = initial_sessions[traj], await self.sessions.get(traj)
            if before["sandbox_id"] == after["sandbox_id"]:
                same += 1
                continue
            migrated += 1
            exact += after.get("recovered") == "exact"
            divergent += after.get("recovered") == "divergent"
            reasons[after.get("recovery_reason", "?")] += 1
            if "recovery_ms" in after:
                recovery_ms.append(int(after["recovery_ms"]))
                # fenced_at_ms is Redis TIME on 406, the same clock as fired_ms.
                fault_to_restore_ms.append(int(after["fenced_at_ms"]) + int(after["recovery_ms"]) - fired_ms)
        return {"fault_backend": fault, "fault_fired_ms": fired_ms, "fault_output": output, "victims": len(victims),
                "victims_same_sandbox": same, "victims_migrated": migrated, "migrated_exact": exact,
                "migrated_divergent": divergent, "migration_reasons": dict(reasons),
                "victim_recovery_ms": sorted(recovery_ms), "victim_fault_to_restore_ms": sorted(fault_to_restore_ms),
                **self.token_report(token_stats)}

    async def drop_token_writes(self, events, fired_ms, stats):
        """Model replication lag on the token sets: once the replica is promoted, delete every token
        taken in the last --drop-token-writes-ms before the fault, as if those writes never reached it.
        A token's score is its expiry (taken at + lease), on the old master's clock, which is 406's."""
        while not any(channel == "+switch-master" for _, channel, _ in events):
            await asyncio.sleep(0.01)
        dropped = {}
        for backend, tokens in self.tokens.items():
            cutoff = fired_ms + tokens.lease_ms - self.args.drop_token_writes_ms
            while True:
                try:
                    dropped[backend] = await self.redis.zremrangebyscore(tokens.key, cutoff, "+inf")
                    break
                except RedisError:
                    await asyncio.sleep(0.05)
        stats["dropped_at_ms"] = now_ms() - fired_ms
        stats["dropped"] = dropped

    async def watch_tokens(self, stats):
        """Every 100 ms, compare each backend's real in-flight executions and token-set size with its limit."""
        while True:
            at = now_ms()
            for backend, tokens in self.tokens.items():
                row = stats.setdefault(backend, {"samples": 0, "over_samples": 0, "over_ms": [],
                                                 "over_max": 0, "zcard_max": 0, "zcard_errors": 0})
                row["samples"] += 1
                if self.inflight[backend] > tokens.limit:
                    row["over_samples"] += 1
                    row["over_ms"].append(at)
                    row["over_max"] = max(row["over_max"], self.inflight[backend] - tokens.limit)
                try:
                    row["zcard_max"] = max(row["zcard_max"], await self.redis.zcard(tokens.key))
                except RedisError:
                    row["zcard_errors"] += 1
            await asyncio.sleep(0.1)

    def token_report(self, stats):
        if not self.tokens:
            return {}
        watch = getattr(self, "master_watch", None)
        report = {"dropped": stats.get("dropped"), "dropped_at_ms": stats.get("dropped_at_ms"),
                  "master_changes_seen": len(watch.changes) if watch else None}
        for backend, tokens in self.tokens.items():
            row = stats.get(backend, {})
            over = row.get("over_ms", [])
            report[backend] = {"limit": tokens.limit, "inflight_peak": self.inflight_peak[backend],
                               "over_samples": row.get("over_samples", 0), "samples": row.get("samples", 0),
                               "over_span_ms": over[-1] - over[0] if over else 0,
                               "over_max": row.get("over_max", 0),
                               "over_first_ms": over[0] - self.fault_fired_ms if over else None,
                               "zcard_max": row.get("zcard_max", 0), "zcard_errors": row.get("zcard_errors", 0)}
        return {"tokens": report}

    async def watch_epochs(self, trajectories, epochs):
        """Sample every session epoch; count any decrease (an acknowledged fence lost in failover)."""
        highest = {}
        while True:
            for traj in trajectories:
                try:
                    value = await self.redis.hget(self.keys.session(traj), "epoch")
                except RedisError:
                    continue
                if value is None:
                    continue
                epochs["samples"] += 1
                if int(value) < highest.get(traj, 0):
                    epochs["rollbacks"] += 1
                highest[traj] = max(highest.get(traj, 0), int(value))
            await asyncio.sleep(0.1)

    async def watch_sentinel(self, events):
        host, port = self.args.sentinel.split(",")[0].split(":")
        async with Redis(host=host, port=int(port), decode_responses=True) as sentinel:
            async with sentinel.pubsub() as pubsub:
                await pubsub.psubscribe("*")
                async for message in pubsub.listen():
                    if message["type"] == "pmessage":
                        events.append((now_ms(), message["channel"], message["data"]))

    async def duplicate_commits(self, trajectories):
        """Committed journal entries beyond one per turn: a second accepted commit for the same call."""
        extra = 0
        for traj in trajectories:
            turns = [json.loads(row)["turn"] for row in await self.redis.lrange(self.keys.journal(traj), 0, -1)]
            extra += len(turns) - len(set(turns))
        return extra

    async def later_turns(self, trajectories):
        for number in (4, 5, 6):
            await self.all_turns(trajectories, number)

    async def run(self, scenario):
        trajectories = [f"trajectory-{i}" for i in range(self.args.trajectories)]
        extra = {}
        TALLY.pending.clear()
        TALLY.recovered.clear()
        TALLY.stale_commits = 0
        TALLY.interrupted.clear()
        TALLY.code_run_ms.clear()
        TALLY.token_wait_ms.clear()
        TALLY.on_spare = TALLY.read_back = TALLY.retried_in_place = 0
        restored = False
        if scenario in ("M_E1", "M_E4") and not self.args.fault_cmd:
            raise RuntimeError(f"{scenario} needs --fault-cmd")
        await ensure_group(self.redis, self.keys)
        try:
            extras = [self.spares.run()] if self.spares else []
            if self.args.token_cooldown_ms:
                set_cooldown(self.args.token_cooldown_ms / 1000)
                self.master_watch = MasterWatch(self.redis, self.keys, self.args.token_cooldown_ms)
                extras.append(self.master_watch.run())
            async with background(self.monitor.run(), *extras):
                async def healthy():
                    return len(await self.recovery.eligible()) == len(DOMAINS)
                await eventual(healthy)
                async with background(*self.workers("initial-reclaim")):
                    for number in (1, 2, 3):
                        await self.all_turns(trajectories, number)
                initial_sessions = {traj: await self.sessions.get(traj) for traj in trajectories}
                locations = {traj: session.get("backend", "?") for traj, session in initial_sessions.items()}
                fault = self.args.fault_backend
                victims = [traj for traj in trajectories if locations[traj] == fault]
                print(json.dumps({"scenario": scenario, "placement": dict(Counter(locations.values())),
                                  "fault_backend": fault, "victims": len(victims)}), flush=True)
                if scenario in ("C2", "C3", "C5", "M_E1") and not victims:
                    raise RuntimeError(f"no trajectory on faulted backend {fault}")
                remaining = trajectories
                if scenario == "C1":
                    await self.crash_worker(trajectories[0])
                    remaining = trajectories[1:]
                elif scenario == "C6":
                    target = victims[0] if victims else trajectories[0]
                    await self.stale_commit(target)
                    extra["stale_commits_rejected"] = 1
                    remaining = [traj for traj in trajectories if traj != target]
                elif scenario == "C4":
                    extra.update(await self.redis_restart())
                elif scenario == "C2":
                    await command("tmux", "send-keys", "-t", f"=agentenv-sched-osb-{fault}:", "C-c")
                    await eventual(lambda: self.health(fault, "degraded"))
                    extra["health_after_fault"] = "degraded"
                elif scenario == "C3":
                    await command("bash", str(BACKENDS), "down", fault)
                    await eventual(lambda: self.health(fault, "dead"))
                    extra["health_after_fault"] = "dead"
                async with background(*self.workers("final-reclaim")):
                    if scenario in ("M_E1", "M_E4"):
                        extra.update(await self.machine_fault(trajectories, victims, initial_sessions))
                    elif scenario == "C5":
                        async with self.latency(victims[0]):
                            await self.all_turns(remaining, 4)
                        extra["delayed_call_s"] = next(row[3] for row in self.outputs if row[:2] == (victims[0], 4))
                    else:
                        await self.all_turns(remaining, 4)
                    if scenario not in ("M_E1", "M_E4"):
                        for number in (5, 6):
                            await self.all_turns(trajectories, number)
                if scenario == "M_E4" and self.args.restore_cmd:
                    # Keep the failover measurements even if putting the master back fails.
                    try:
                        extra["restore_output"] = await self.shell(self.args.restore_cmd)
                    except RuntimeError as error:
                        extra["restore_error"] = str(error)
                    restored = True
                elif scenario == "M_E1" and self.args.restore_cmd:
                    extra["restore_output"] = await self.shell(self.args.restore_cmd)
                    if scenario == "M_E1":
                        await eventual(lambda: self.health(fault, "healthy"), timeout=120)
                    restored = True
                if scenario == "C2":
                    direct = 0
                    recovered_due_to_execution = 0
                    for traj in victims:
                        snapshot = initial_sessions[traj]
                        current = await self.sessions.get(traj)
                        if snapshot["epoch"] == current["epoch"] and snapshot["sandbox_id"] == current["sandbox_id"]:
                            direct += 1
                        elif current.get("recovery_reason") == "execution_unconfirmed" and current.get("recovered") == "exact":
                            recovered_due_to_execution += 1
                        else:
                            raise RuntimeError(f"C2 changed {traj} without verified execution recovery: {current}")
                    if not direct or not await self.health(fault, "degraded"):
                        raise RuntimeError("C2 did not demonstrate direct sandbox execution while management was offline")
                    extra.update(same_sandbox=direct, execution_recoveries=recovered_due_to_execution)
                if scenario == "C3":
                    for traj in victims:
                        session = await self.sessions.get(traj)
                        assert session["backend"] != fault and session["recovered"] == "exact", session
                pending = (await self.redis.xpending(self.keys.calls, GROUP))["pending"]
                assert not pending or self.args.tolerate_loss
                recovery_times = []
                attempts = 0
                for traj in trajectories:
                    session = await self.sessions.get(traj)
                    if "recovery_ms" in session:
                        recovery_times.append(int(session["recovery_ms"]))
                    for turn in range(1, 7):
                        attempts += int(await self.redis.hget(self.keys.request(f"{traj}:{turn}"), "runs") or 0)
                by_backend = {}
                for traj, _, _, seconds in self.outputs:
                    by_backend.setdefault(locations[traj], []).append(seconds)
                extra.update(
                    p50_by_initial_backend_s={name: median(values) for name, values in sorted(by_backend.items())},
                    wrong_final_values=sum(value != FINAL for traj, value in self.expected.items()
                                           if traj not in self.broken),
                    pending_after=dict(TALLY.pending), recoveries_logged=dict(TALLY.recovered),
                    unconfirmed=TALLY.pending.get("ExecutionUnconfirmed", 0),
                    stale_commits_rejected=TALLY.stale_commits,
                    interrupted_phases=dict(TALLY.interrupted),
                    turn_wall_s=self.turn_wall_s,
                    token_wait_ms_by_backend={name: {"p50": round(median(v), 1), "p95": round(sorted(v)[int(len(v) * 0.95)], 1),
                                                     "max": round(max(v), 1), "sum_s": round(sum(v) / 1000, 1)}
                                              for name, v in sorted(TALLY.token_wait_ms.items())},
                    code_run_p50_ms_by_backend={name: round(median(values), 1)
                                                for name, values in sorted(TALLY.code_run_ms.items())},
                    accepted_duplicate_commits=await self.duplicate_commits(trajectories),
                    code_run_p95_ms_by_backend={name: round(sorted(values)[int(len(values) * 0.95)], 1)
                                                for name, values in sorted(TALLY.code_run_ms.items())},
                    inflight_peak_by_backend=dict(sorted(self.inflight_peak.items())),
                    trial_wall_s=round(time.monotonic() - self.started, 1),
                    recoveries_on_spare=TALLY.on_spare, results_read_back=TALLY.read_back,
                    retried_in_place=TALLY.retried_in_place,
                )
                return {"scenario": scenario, "trajectories": len(self.expected), "correct_calls": len(self.outputs),
                        "final_values": sorted(set(self.expected.values())), "initial_backends": dict(Counter(locations.values())),
                        "recovered_trajectories": len({traj for traj, _, recovered, _ in self.outputs if recovered == "exact"}),
                        "recovery_ms": sorted(recovery_times), "extra_execution_attempts": attempts - len(self.outputs),
                        "call_latencies_s": [row[3] for row in self.outputs], "pending": pending, **extra}
        finally:
            try:
                if scenario in ("C2", "C3"):
                    await command("bash", str(BACKENDS), "up", self.args.fault_backend)
                if scenario in ("M_E1", "M_E4") and self.args.restore_cmd and not restored:
                    print(await self.shell(self.args.restore_cmd), flush=True)
            finally:
                await self.close(trajectories)


async def main(args):
    for item in args.extra_domain:
        name, _, domain = item.partition("=")
        DOMAINS[name] = domain
    async with AsyncExitStack() as stack:
        if args.sentinel:
            # Discover the master through Sentinel; the clients follow a failover on reconnect.
            nodes = [(host, int(port)) for host, port in (item.split(":") for item in args.sentinel.split(","))]
            sentinel = Sentinel(nodes, socket_timeout=1, decode_responses=True)
            redis = await stack.enter_async_context(
                sentinel.master_for(args.sentinel_master, decode_responses=True, socket_timeout=2))
            waiter = await stack.enter_async_context(
                sentinel.master_for(args.sentinel_master, decode_responses=True, socket_timeout=None))
        else:
            redis = await stack.enter_async_context(Redis.from_url(args.redis_url, decode_responses=True))
            waiter = await stack.enter_async_context(
                Redis.from_url(args.redis_url, decode_responses=True, socket_timeout=None))
        toxics = await stack.enter_async_context(
            httpx.AsyncClient(base_url=args.toxiproxy, timeout=5, trust_env=False))
        if args.child:
            trial = Trial(args, redis, waiter, toxics, args.child)
            async def pause(call):
                await redis.set(f"{trial.keys.prefix}:crash-ready", call.call_id)
                await asyncio.Event().wait()
            worker = trial.worker("kill-target")
            if args.crash_phase == "before":
                worker.before_execution = pause
            else:
                worker.after_execution = pause
            async with background(Reclaimer(worker).run()):
                await worker.run()
            return
        results = []
        for scenario in args.scenario:
            for repetition in range(args.repeats):
                trial = Trial(args, redis, waiter, toxics, f"agentenv:sched:chaos:{uuid4().hex}")
                try:
                    result = await trial.run(scenario)
                    results.append({"repeat": repetition + 1, **result})
                    latencies = result["call_latencies_s"]
                    public = {key: value for key, value in results[-1].items() if key != "call_latencies_s"}
                    print(json.dumps({**public, "call_p50_s": median(latencies), "longest_call_s": max(latencies)}),
                          flush=True)
                except Exception as error:
                    results.append({"scenario": scenario, "repeat": repetition + 1, "failure": str(error),
                                    "interrupted_phases": dict(TALLY.interrupted),
                                    "pending_after": dict(TALLY.pending)})
                    print(json.dumps(results[-1]), flush=True)
                    traceback.print_exception(error)
                    if not args.keep_going:
                        raise
        summary = {}
        for scenario in args.scenario:
            passed = [row for row in results if row["scenario"] == scenario and "failure" not in row]
            latencies = sorted(value for row in passed for value in row["call_latencies_s"])
            metrics = {"passed": len(passed), "attempted": args.repeats, "latency_samples": len(latencies)}
            if latencies:
                metrics["call_p50_s"] = median(latencies)
            if len(latencies) >= 100:
                metrics["call_p99_s"] = latencies[ceil(0.99 * len(latencies)) - 1]
            summary[scenario] = metrics
        print(json.dumps({"matrix": summary}), flush=True)
        if any("failure" in row for row in results):
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-url", default="redis://127.0.0.1:6393/0")
    parser.add_argument("--toxiproxy", default="http://127.0.0.1:18474")
    parser.add_argument("--scenario", nargs="+", choices=[*(f"C{i}" for i in range(7)), "M_E1", "M_E4"],
                        default=["C1"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--trajectories", type=int, default=16)
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--child")
    parser.add_argument("--crash-phase", choices=("before", "after"), default="after")
    parser.add_argument("--extra-domain", action="append", default=[], metavar="NAME=HOST:PORT",
                        help="add a backend, e.g. 4=127.0.0.1:18195 (a Mac backend through the reverse tunnel)")
    parser.add_argument("--fault-backend", default="2", help="backend that C2/C3/C5/M_E1 fault (default 2)")
    parser.add_argument("--fault-at", type=float, default=1.0, help="M_E1: seconds into the turn 4-6 load")
    parser.add_argument("--fault-cmd", help="M_E1: shell command that injects the machine fault")
    parser.add_argument("--sentinel", help="M_E4: comma-separated sentinel host:port list; replaces --redis-url")
    parser.add_argument("--sentinel-master", default="dualmaster")
    parser.add_argument("--wait-replicas", type=int, default=0, help="WAIT for this many replicas after commits")
    parser.add_argument("--wait-timeout-ms", type=int, default=100)
    parser.add_argument("--tolerate-loss", action="store_true",
                        help="record lost or wrong turn results instead of failing the trial (M_E4)")
    parser.add_argument("--workers", type=int, default=2, help="normal workers per trial (default 2)")
    parser.add_argument("--token-limit", action="append", default=[], metavar="ID=N",
                        help="cap concurrent executions on backend ID at N (per-backend tokens)")
    parser.add_argument("--drop-token-writes-ms", type=int, default=0,
                        help="M_E4: after promotion, delete tokens taken this many ms before the fault "
                             "(models writes lost to replication lag)")
    parser.add_argument("--token-cooldown-ms", type=int, default=0,
                        help="after a Redis master change, hand out no new tokens for this long (0 = off)")
    parser.add_argument("--spares", type=int, default=0,
                        help="ready sandboxes kept per healthy backend for recovery (0 = none)")
    parser.add_argument("--exec-sleep", type=float, default=0.0,
                        help="seconds each turn sleeps inside the sandbox, to keep tokens held")
    parser.add_argument("--exec-work", type=int, default=0,
                        help="loop iterations each turn runs inside the sandbox (fixed CPU work)")
    parser.add_argument("--no-fast-retry", dest="fast_retry", action="store_false",
                        help="leave a begun call that was handed back to the Reclaimer's idle threshold")
    parser.add_argument("--reclaim-concurrency", type=int, default=1,
                        help="calls the Reclaimer handles at once (default 1)")
    parser.add_argument("--reclaim-idle-ms", type=int, default=15_000, help="Reclaimer idle threshold (default 15000)")
    parser.add_argument("--restore-cmd", help="M_E1: shell command that restores the backend before cleanup")
    asyncio.run(main(parser.parse_args()))
