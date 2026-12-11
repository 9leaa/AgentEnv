#!/usr/bin/env bash
# End-to-end run (docs/2026-12-09-端到端方案.md): verl GRPO (Qwen3-1.7B + LoRA) -> StatefulCodeTool ->
# scheduler with three isolation pools -> runc / gVisor / Kata sandboxes, failed samples handled by
# grpo_valid_only exclude_min_k.
#   group A: stateful, no faults, recovery on      group B: stateful, faults, recovery OFF
#   group C: stateful, faults, recovery on         group D: fresh session per call, no faults
# Usage (406, ~/AgentEnv, inside tmux): bash scripts/e2e/run_e2e.sh GROUP SEED [STEPS] [FAULT_PLAN]
# Needs the OSB pool servers r1 r2 g1 g2 k1 up (scripts/pools/osb.sh start r1 r2 g1 g2 k1).
set -euo pipefail
group=${1:?group A|B|C|D}; seed=${2:?seed}; steps=${3:-30}
plan=${4:-6:g1_down:60,12:kill_runc_worker:5,18:redis_restart:2,24:k1_down:90}
root=$(cd "$(dirname "$0")/../.." && pwd); cd "$root"
data=${E2E_DATA:-$root/artifacts/e2e/data}
model=$root/models/Qwen3-1.7B-70d244cc
py=$root/third_party/verl/.venv/bin/python
sched_py="$root/.venv-osb/bin/python -u"
test -s "$data/train.parquet" && test -s "$data/val.parquet"
tag="e2e-${group}-s${seed}-$(date +%s)"
out=$root/artifacts/d3/$tag
mkdir -p "$out"
export E2E_REDIS=agentenv-e2e-redis-$seed E2E_RUNC_WORKER=e2e-runc-$tag
prefix="agentenv:e2e:$tag"
docker=(docker --host unix:///var/run/docker.sock)
set -a; source .env.osb; set +a
export PYTHONPATH="$root:/data/agentenv-ssd/agentenv-sched/s1-python"
sandboxes() { DOCKER_HOST=unix:///run/docker-agentenv.sock docker ps -aq --filter label=opensandbox.io/id | wc -l; }
sandboxes >"$out/sandboxes_before.txt"
for id in r1 r2 g1 g2 k1; do bash scripts/pools/osb.sh status "$id" | grep -q up || { echo "backend $id down" >&2; exit 2; }; done

# Own Redis (AOF everysec) so a restart touches nothing else.
"${docker[@]}" rm -f "$E2E_REDIS" >/dev/null 2>&1 || true
mkdir -p "$out/redis"
# A fixed host port chosen free now: with "-p 127.0.0.1::6379" Docker picks a new port when the container is
# started again, so the redis_restart fault left the scheduler on a dead port (12-10, run B-s42 from step 13).
redis_port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
"${docker[@]}" run -d --name "$E2E_REDIS" -p 127.0.0.1:$redis_port:6379 --user "$(id -u):$(id -g)" \
    -v "$out/redis:/data" redis:8-alpine redis-server --dir /data --appendonly yes --appendfsync everysec >/dev/null
until "${docker[@]}" exec "$E2E_REDIS" redis-cli ping 2>/dev/null | grep -q PONG; do sleep 0.5; done
redis_url=redis://127.0.0.1:$redis_port/0

backends=(--backend r1=127.0.0.1:18101 --backend r2=127.0.0.1:18102 --backend g1=127.0.0.1:18103
          --backend g2=127.0.0.1:18104 --backend k1=127.0.0.1:18105
          --capability r1:iso=runc,lim=1 --capability r2:iso=runc,lim=1
          --capability g1:iso=gvisor,platform=systrap,lim=1 --capability g2:iso=gvisor,platform=kvm,lim=1
          --capability k1:iso=microvm,lim=1)
recover=(--recover --spares 1); [ "$group" = B ] && recover=()
# sandboxes alive at once per backend, shared by both scheduler processes (agentenv_sched/live.py; plan §12.4)
live_limits=()
for item in ${E2E_LIVE_LIMITS:-$(cat artifacts/e2e-live-limits 2>/dev/null)}; do live_limits+=(--live-limit "$item"); done
common=("${live_limits[@]}" --redis-url "$redis_url" --prefix "$prefix" "${backends[@]}" "${recover[@]}" --execution-timeout 15 --create-limit ${E2E_CREATE_LIMIT:-6} --request-timeout ${E2E_REQUEST_TIMEOUT:-150} --ready-timeout ${E2E_READY_TIMEOUT:-150} --probe-timeout ${E2E_PROBE_TIMEOUT:-5} --cell-limit ${E2E_CELL_LIMIT:-10})
# Process 1: health monitor, every pool's reclaimer, gVisor and microVM workers.
$sched_py scripts/run_sched_service.py "${common[@]}" --name "e2e-main-$tag" \
    --pool-workers runc=0 --pool-workers gvisor=${E2E_GVISOR_WORKERS:-16} \
    --pool-workers microvm=${E2E_MICROVM_WORKERS:-6} >"$out/sched-main.log" 2>&1 &
main_pid=$!
# Process 2: runc workers only, restarted by this loop when the fault agent kills it.
touch "$out/RUNNING"
( while [ -f "$out/RUNNING" ]; do
      $sched_py scripts/run_sched_service.py "${common[@]}" --name "$E2E_RUNC_WORKER" --role worker --no-monitor \
          --pool-workers runc=${E2E_RUNC_WORKERS:-12} >>"$out/sched-runc.log" 2>&1 || true
      echo "runc worker exited $(date +%s.%N)" >>"$out/sched-runc-restarts.log"
      sleep 1
  done ) &
runc_loop=$!
cleanup() {
    rm -f "$out/RUNNING"; touch "$out/STOP"
    pkill -INT -f -- "--name $E2E_RUNC_WORKER" 2>/dev/null || true
    kill -INT "$main_pid" 2>/dev/null || true; wait "$main_pid" 2>/dev/null || true
    wait "$runc_loop" 2>/dev/null || true
    [ -n "${fault_pid:-}" ] && { kill "$fault_pid" 2>/dev/null || true; }
    [ -n "${stall_watch:-}" ] && { kill "$stall_watch" 2>/dev/null || true; }
    [ -n "${mem_watch:-}" ] && { kill "$mem_watch" 2>/dev/null || true; }
    [ -n "${oom_watch:-}" ] && { kill "$oom_watch" 2>/dev/null || true; }
    [ -n "${hang_watch:-}" ] && { kill "$hang_watch" 2>/dev/null || true; }  # a trainer killed early never prints its final line
    third_party/verl/.venv/bin/ray stop --force >/dev/null 2>&1 || true  # vLLM workers left by a hung trainer
    sleep 50  # orphan reaper checks run up to 45 s after a failed create
    sandboxes >"$out/sandboxes_after.txt" || true  # compare with sandboxes_before.txt: must be equal
    # A run stopped mid-step leaves its sessions' sandboxes (C-s43, 12-12: 19); they are not under the next
    # run's live cap, so remove this run's own (label run = the scheduler's run label) and count them.
    run_label=$(printf %s "$prefix" | sha256sum | cut -c1-32)
    left=$(DOCKER_HOST=unix:///run/docker-agentenv.sock docker ps -aq --filter "label=run=$run_label" \
        --filter label=purpose=agentenv-sched)
    echo "$left" | grep -c . >"$out/sandboxes_removed.txt" || true
    [ -n "$left" ] && { DOCKER_HOST=unix:///run/docker-agentenv.sock docker rm -f $left >/dev/null 2>&1 || true; }
    # sessions not yet Closed (must be 0) and their states; all keys under the run's prefix for reference
    $sched_py - "$redis_url" "$prefix" >"$out/leftover_sessions.json" <<'PY' || true
import asyncio, collections, json, sys
from redis.asyncio import Redis
async def main(url, prefix):
    redis = Redis.from_url(url, decode_responses=True)
    states = collections.Counter()
    async for key in redis.scan_iter(match=f"{prefix}:sess:*"):
        if await redis.type(key) == "hash":
            states[await redis.hget(key, "state")] += 1
    print(json.dumps({"states": states, "not_closed": sum(n for s, n in states.items() if s != "Closed")}))
asyncio.run(main(*sys.argv[1:3]))
PY
    "${docker[@]}" exec "$E2E_REDIS" redis-cli --scan --pattern "$prefix:*" | wc -l >"$out/leftover_keys.txt" || true
    # Per-trajectory keys that never expire; the next run of this seed recreates Redis, so count them now
    "${docker[@]}" exec "$E2E_REDIS" sh -c "redis-cli --scan --pattern '$prefix:*' | while read k; do
        [ \"\$(redis-cli TTL \"\$k\")\" = -1 ] && echo \"\$k\"; done" |
        awk -F: '$4 ~ /^(trajectory|sess|req|res)$/ {n[$4]++} END {for (k in n) print k, n[k]}' \
        >"$out/leftover_no_ttl.txt" || true
    "${docker[@]}" stop "$E2E_REDIS" >/dev/null 2>&1 || true
}
trap cleanup EXIT
# Wait until the health monitor has seen every backend healthy; a call submitted earlier cannot reserve a
# backend and waits for the idle threshold (probe 12-09: first turn 34 s).
for _ in $(seq 120); do
    healthy=0
    for id in r1 r2 g1 g2 k1; do
        [ "$("${docker[@]}" exec "$E2E_REDIS" redis-cli get "$prefix:backend:$id:alive")" = healthy ] && healthy=$((healthy + 1))
    done
    [ "$healthy" = 5 ] && break
    sleep 1
done
echo "healthy backends: $healthy/5" | tee "$out/health_at_start.txt"
[ "$healthy" = 5 ]
if [ "${E2E_PROBE_ONLY:-0}" = 1 ]; then  # CPU check of the scheduler layout, no training
    for n in ${E2E_PROBE_N:-}; do  # capacity check: N trajectories at once, one summary line each
        $sched_py scripts/e2e/probe_pools.py "$redis_url" "$prefix" "$n" | tee -a "$out/capacity.jsonl"
        sleep 20
    done
    [ -n "${E2E_PROBE_N:-}" ] || $sched_py scripts/e2e/probe_pools.py "$redis_url" "$prefix" | tee "$out/probe.jsonl"
    exit 0
fi

"$py" - "$root" "$out" "$redis_url" "$prefix" "$group" <<'PY'
import os
from pathlib import Path
import sys
import yaml
root, out = Path(sys.argv[1]), Path(sys.argv[2])
redis_url, prefix, group = sys.argv[3:6]
config = yaml.safe_load((root / "configs/tools/stateful_code_tool.yaml").read_text())
tool = config["tools"][0]
tool["config"].update(redis_url=redis_url, prefix=prefix, timeout=300, backlog_limit=512)  # 64 trajectories in flight
if group == "D":  # same wording as the premise check's fresh tool
    tool["config"]["fresh_session"] = True
    # a new sandbox per call: cap calls in flight per agent loop worker (about 8 workers), see the tool
    tool["config"]["max_concurrent_calls"] = int(os.environ.get("E2E_D_CONCURRENCY", "2"))
    tool["tool_schema"]["function"]["description"] = ("Run Python in a fresh session. Use print() to return output. "
                                                      "Variables and sandbox files do not persist between calls.")
(out / "tool_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY

if [ "$group" = B ] || [ "$group" = C ]; then
    log_glob="$out/gpu-train-*.log"
    ( until ls $log_glob >/dev/null 2>&1; do sleep 2; done
      exec $sched_py scripts/e2e/faults.py "$(ls $log_glob | head -1)" "$out/faults.jsonl" "$plan" ) >"$out/faults.log" 2>&1 &
    fault_pid=$!
fi

until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do
    echo "waiting for the GPU: $processes"; sleep 60
done
# verl prints its final metrics and then often hangs in vLLM shutdown (12-09: val-only and smoke runs both
# stayed alive for 20+ min). Give it 90 s after the final line, then end this run's trainer.
( until grep -q "Final validation metrics" $out/gpu-train-*.log 2>/dev/null; do sleep 10; done
  sleep 90; pkill -TERM -u "$(id -u)" -f "main_ppo.*grpo_d3_$tag" ; sleep 20
  pkill -KILL -u "$(id -u)" -f "main_ppo.*grpo_d3_$tag" ) >/dev/null 2>&1 &
hang_watch=$!
# 12-10: run A-s42 stalled in step 10 for 11 h (verl: "running: 1, finished: 7"; the scheduler had no pending
# call). A step takes under 10 min and a validation 12 min, so with no new rollout or validation file for
# E2E_STALL_MIN minutes after step 1 the run is marked HUNG and its trainer ended.
( stall=$(( ${E2E_STALL_MIN:-35} * 60 ))
  until [ -f "$out/rollouts/1.jsonl" ]; do sleep 30; done
  while sleep 60; do
      newest=$(stat -c %Y "$out"/rollouts/*.jsonl "$out"/validation/*.jsonl 2>/dev/null | sort -n | tail -1)
      if [ $(( $(date +%s) - newest )) -gt "$stall" ]; then
          echo "$(date +%FT%T) no new rollout for ${E2E_STALL_MIN:-35} min" >"$out/HUNG"
          # stacks of the stalled workers first (agentenv_tools/hang_dump.py; py-spy needs ptrace, not allowed)
          touch "$out/hang/DUMP"; sleep 20
          # a worker whose watcher thread cannot run leaves no dump (run C-s43): record its threads' states
          for pid in $(pgrep -u "$(id -u)" -f "^ray::AgentLoopWorker"); do
              echo "== $pid"; ps -L -o tid,stat,pcpu,wchan:32,comm -p "$pid"
          done >"$out/hang/threads.txt" 2>&1
          pkill -TERM -u "$(id -u)" -f "main_ppo.*grpo_d3_$tag"; sleep 20
          pkill -KILL -u "$(id -u)" -f "main_ppo.*grpo_d3_$tag"; exit 0
      fi
  done ) >/dev/null 2>&1 &
stall_watch=$!
# 12-11: most stalls were Ray's memory monitor killing agent loop workers (node memory over 95 %, raylet.out
# "Killing 1 worker(s)"); verl then waits for their prompts for ever. End the run at the first such kill.
( started=$(date +%s)
  until s=$(readlink -f /tmp/ray/session_latest) && [ "$(stat -c %Y "$s")" -ge "$started" ]; do sleep 10; done
  until grep -qE "Killing [0-9]+ worker" "$s/logs/raylet.out" 2>/dev/null; do sleep 20; done
  { echo "$(date +%FT%T) Ray memory monitor killed a worker ($s)"
    grep -E "Killing [0-9]+ worker" "$s/logs/raylet.out" | grep -oE "^\[[^]]*\]|was [0-9.]+GB / [0-9.]+GB|pid=[0-9]+" | paste -sd" "
  } >"$out/HUNG"
  free -m >"$out/hang/memory.txt" 2>&1
  ps -eo user,pid,rss,comm --sort=-rss | head -30 >>"$out/hang/memory.txt" 2>&1
  pkill -TERM -u "$(id -u)" -f "main_ppo.*grpo_d3_$tag"; sleep 20
  pkill -KILL -u "$(id -u)" -f "main_ppo.*grpo_d3_$tag" ) >/dev/null 2>&1 &
oom_watch=$!
# node memory every 30 s (used = total - available, as Ray's memory monitor counts it) and our own RSS by process kind
( echo "time used_mb avail_mb swap_used_mb ours_rss_mb root_rss_mb top3 | shared_mb | root by command: name count total_mb (top 4)"
  while sleep 30; do
      read -r used avail < <(free -m | awk '/^Mem:/{print $2-$7, $7}')
      swap=$(free -m | awk '/^Swap:/{print $3}')
      ours=$(ps -u "$(id -u)" -o rss= | awk '{s+=$1} END{print int(s/1024)}')
      root=$(ps -u 0 -o rss= | awk '{s+=$1} END{print int(s/1024)}')
      # awk 'NR<=n' and not head: head exits early, the writer gets SIGPIPE, and pipefail ends this loop
      top=$(ps -u "$(id -u)" -o rss=,comm= --sort=-rss | awk 'NR<=3{printf "%s:%d ", $2, $1/1024}')
      shared=$(free -m | awk '/^Mem:/{print $5}')
      byroot=$(ps -u 0 -o rss=,comm= | awk '{n[$2]++; s[$2]+=$1} END{for(k in s) printf "%d %s %d\n", s[k]/1024, k, n[k]}' \
               | sort -rn | awk 'NR<=4{printf "%s:%d:%d ", $2, $3, $1}')
      echo "$(date +%T) $used $avail $swap $ours $root $top| $shared | $byroot"
  done ) >"$out/memory.log" 2>&1 &
mem_watch=$!
mkdir -p "$out/hang"; export AGENTENV_HANG_DIR="$out/hang"  # where stalled workers write their stacks
export AGENTENV_GENERATE_TIMEOUT=${E2E_GENERATE_TIMEOUT:-240}  # a model turn with no answer ends as infra (stateful_loop.py)
export AGENTENV_TOOL_TIMEOUT=${E2E_TOOL_TIMEOUT:-420}  # likewise one tool call (the client gives up at 300 s)
export VERL_USE_EXTERNAL_MODULES=agentenv_adv.trainer
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-640} bash scripts/run_d3.sh "$tag" "$steps" \
    trainer.use_v1=true trainer.v1.trainer_mode=agentenv_sync trainer.resume_mode=disable \
    algorithm.adv_estimator=grpo_valid_only ++algorithm.grpo_failure_policy=exclude_min_k ++algorithm.grpo_min_k=2 \
    "++algorithm.grpo_trace_path=$out/advantages.jsonl" \
    "data.seed=$seed" "actor_rollout_ref.rollout.seed=$seed" "actor_rollout_ref.actor.data_loader_seed=$seed" \
    "data.train_files=['$data/train.parquet']" "data.val_files=['$data/val.parquet']" \
    "actor_rollout_ref.model.path=$model" ++data.apply_chat_template_kwargs.enable_thinking=false \
    data.train_batch_size=${E2E_BATCH:-8} actor_rollout_ref.actor.ppo_mini_batch_size=${E2E_BATCH:-8} actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
    'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
    actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=false \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=128 \
    actor_rollout_ref.rollout.multi_turn.enable=True actor_rollout_ref.rollout.multi_turn.format=hermes \
    "actor_rollout_ref.rollout.multi_turn.tool_config_path=$out/tool_config.yaml" \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5 actor_rollout_ref.rollout.multi_turn.max_parallel_calls=${E2E_PARALLEL_CALLS:-$(cat artifacts/e2e-parallel-calls 2>/dev/null || echo 3)} \
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=$root/configs/tools/stateful_agent_loop.yaml" \
    actor_rollout_ref.rollout.agent.default_agent_loop=agentenv_stateful \
    actor_rollout_ref.rollout.agent.num_workers=${E2E_AGENT_WORKERS:-$(cat artifacts/e2e-agent-workers 2>/dev/null || echo 8)} \
    ++actor_rollout_ref.actor.checkpoint.save_lora_only=true trainer.save_freq=-1 \
    trainer.val_before_train=true trainer.test_freq=${TEST_FREQ:-$(cat artifacts/e2e-test-freq 2>/dev/null || echo 5)} trainer.total_epochs=1 \
    data.val_max_samples=-1 data.val_batch_size=8 "trainer.validation_data_dir=$out/validation" \
    actor_rollout_ref.rollout.val_kwargs.n=1 actor_rollout_ref.rollout.val_kwargs.do_sample=false \
    "reward.custom_reward_function.path=$root/rewards/e2e_final_answer.py" reward.custom_reward_function.name=compute_score \
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$PYTHONPATH" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=agentenv_adv.trainer \
    "${@:5}"
read -r marker code _ <"$out/status"
echo "$tag $marker $code"
[ "$marker" = EXIT ] && exit "$code"
