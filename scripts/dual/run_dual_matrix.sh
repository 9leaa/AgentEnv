#!/usr/bin/env bash
# Run on 406. Same service setup as scripts/run_sched_matrix.sh (Redis 6393 AOF, Toxiproxy 18474,
# backends 2/3) plus backend 4 = the Mac OpenSandbox reached through the reverse tunnel (127.0.0.1:18195).
# Faults on the Mac are fired through the Mac fault agent forwarded to 127.0.0.1:18196.
#   bash scripts/dual/run_dual_matrix.sh                 # E0, then E1-a and E1-b x3
#   bash scripts/dual/run_dual_matrix.sh E0 E1a ...       # chosen parts:
#     E0 (4 backends, no fault)  E0ctl (406 backends only)  E0w (E0 with 4 workers, reclaim idle 5 s)
#     E1a kill -9 Mac server  E1b docker stop Mac sandboxes  E2 cut the tunnel for 30 s
#     E3 weak network through Toxiproxy (run alone; the Mac tunnel must use offset 10000)
#     E4 Redis failover with Sentinel, without and with WAIT 1 100 (run alone; Mac tunnel in E4 mode)
#        E4_EXTRA="--workers 16 --token-limit 1=2 ..." adds chaos options (e.g. per-backend tokens)
#   CHAOS_EXTRA="--spares 2" adds chaos options to every part that runs through chaos()
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source .env.osb
sched_dir=/data/agentenv-ssd/agentenv-sched
export PYTHONPATH=.:$sched_dir/s1-python
export AGENTENV_SCHED_EXECD_IMAGE=${AGENTENV_SCHED_EXECD_IMAGE:-sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/execd:release-1.3.0}
docker=(docker --host unix:///var/run/docker.sock)
redis_container=agentenv-sched-redis-s8
proxy_session=agentenv-sched-toxiproxy-s8
proxy_bin="$sched_dir/bin/toxiproxy-server-2.13.0"
trajectories=${TRAJECTORIES:-24}
agent="curl --noproxy '*' -fsS --max-time 60 -X POST http://127.0.0.1:18196/fault"
common=(--extra-domain 4=127.0.0.1:18195 --trajectories "$trajectories")

mac_port=18195
for part in "$@"; do [[ ${part%%:*} == E3 ]] && mac_port=28195; done  # E3: tunnel offset 10000, Toxiproxy takes 18195
curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:$mac_port/health >/dev/null || {
    echo "Mac backend 127.0.0.1:18195 is not reachable. Run scripts/dual/mac_up.sh on the Mac." >&2; exit 1; }
curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:18196/ping >/dev/null || {
    echo "Mac fault agent 127.0.0.1:18196 is not reachable." >&2; exit 1; }
test -x "$proxy_bin"
ss -H -ltn | awk '$4 ~ /:(6393|18474|18476|16393)$/ { print; busy=1 } END { exit busy }'
if tmux has-session -t "=$proxy_session" 2>/dev/null; then
    echo "Existing $proxy_session session. Check the current experiment." >&2
    exit 1
fi
run_dir=$(mktemp -d "$sched_dir/dual-e0e1-XXXXXX")
mkdir "$run_dir/redis"
echo "Experiment artifacts: $run_dir"
"${docker[@]}" run -d --name "$redis_container" -p 127.0.0.1:6393:6379 \
    --user "$(id -u):$(id -g)" -v "$run_dir/redis:/data" redis:8-alpine \
    redis-server --dir /data --appendonly yes --appendfsync everysec
cleanup() {
    if tmux has-session -t "=$proxy_session" 2>/dev/null; then tmux send-keys -t "=$proxy_session:" C-c; fi
    "${docker[@]}" stop "$redis_container" >/dev/null
    "${docker[@]}" container rm "$redis_container" >/dev/null
    bash scripts/sched_backends.sh down
}
trap cleanup EXIT
tmux new-session -d -s "$proxy_session" bash -c 'log=$1; shift; exec "$@" >>"$log" 2>&1' \
    _ "$run_dir/toxiproxy.log" "$proxy_bin" -host 127.0.0.1 -port 18474
bash scripts/sched_backends.sh up
for backend in 2 3; do
    managed=(docker --host "unix:///run/user/$(id -u)/agentenv-sched/backend-$backend/docker.sock")
    if ! "${managed[@]}" image inspect "$AGENTENV_SCHED_EXECD_IMAGE" >/dev/null 2>&1; then
        "${docker[@]}" save "$AGENTENV_SCHED_EXECD_IMAGE" | "${managed[@]}" load
    fi
done
chaos() { .venv-osb/bin/python -u scripts/sched_chaos.py "${common[@]}" ${CHAOS_EXTRA:-} "$@"; }
status=0
for part in "${@:-E0 E1a E1b}"; do
  for name in $part; do
    repeats=${REPEATS:-3}
    if [[ $name == *:* ]]; then repeats=${name#*:}; name=${name%%:*}; fi   # e.g. E2:1 runs one repeat
    case "$name" in
      E0)  chaos --scenario C0 --repeats 1 2>&1 | tee "$run_dir/E0.log" || status=1 ;;
      E1a) chaos --scenario M_E1 --repeats "$repeats" --keep-going --fault-backend 4 --fault-at 1.0 \
             --fault-cmd "$agent/kill_server" --restore-cmd "$agent/restore" 2>&1 | tee "$run_dir/E1a.log" || status=1 ;;
      E1b) chaos --scenario M_E1 --repeats "$repeats" --keep-going --fault-backend 4 --fault-at 1.0 \
             --fault-cmd "$agent/stop_docker" --restore-cmd "$agent/restore" 2>&1 | tee "$run_dir/E1b.log" || status=1 ;;
      E0ctl) .venv-osb/bin/python -u scripts/sched_chaos.py --trajectories "$trajectories" --scenario C0 --repeats 1 \
             2>&1 | tee "$run_dir/E0ctl.log" || status=1 ;;
      E1bw) chaos --scenario M_E1 --repeats "$repeats" --keep-going --fault-backend 4 --fault-at 1.0 \
             --workers 4 --reclaim-idle-ms 5000 \
             --fault-cmd "$agent/stop_docker" --restore-cmd "$agent/restore" 2>&1 | tee "$run_dir/E1bw.log" || status=1 ;;
      E0w) chaos --scenario C0 --repeats 1 --workers 4 --reclaim-idle-ms 5000 2>&1 | tee "$run_dir/E0w.log" || status=1 ;;
      E2)  chaos --scenario M_E1 --repeats "$repeats" --keep-going --fault-backend 4 --fault-at 1.0 \
             --fault-cmd "$agent/cut_tunnel/30" \
             --restore-cmd "timeout 120 bash -c 'until curl --noproxy \"*\" -fsS -m 2 http://127.0.0.1:18196/ping; do sleep 1; done' && $agent/restore" \
             2>&1 | tee "$run_dir/E2.log" || status=1 ;;
      E3)  .venv-osb/bin/python scripts/dual/e3_toxics.py setup
           for level in ${E3_LEVELS:-lat50 lat200 reset1 reset5 timeout1 timeout5}; do
             .venv-osb/bin/python scripts/dual/e3_toxics.py set "$level"
             echo "E3 level $level" | tee -a "$run_dir/E3.log"
             chaos --scenario C0 --repeats "${E3_REPEATS:-1}" --keep-going 2>&1 | tee -a "$run_dir/E3.log" || status=1
             .venv-osb/bin/python scripts/dual/e3_toxics.py clear
           done
           .venv-osb/bin/python scripts/dual/e3_toxics.py teardown ;;
      E4)  # Redis master + 2 Sentinels on 406, replica + Sentinel on the Mac (tunnel in E4 mode)
           sentinels=127.0.0.1:26391,127.0.0.1:26392,127.0.0.1:26393
           bash scripts/dual/e4_redis.sh up "$run_dir/e4"
           $agent/e4_up
           bash scripts/dual/e4_redis.sh ready 2>&1 | tee -a "$run_dir/E4.log"
           for wait_mode in nowait wait; do
             extra=(); [[ $wait_mode == wait ]] && extra=(--wait-replicas 1 --wait-timeout-ms 100)
             echo "E4 mode $wait_mode" | tee -a "$run_dir/E4.log"
             chaos --scenario M_E4 --repeats "$repeats" --keep-going --sentinel "$sentinels" --tolerate-loss \
               --fault-at 1.0 --fault-cmd "bash scripts/dual/e4_redis.sh kill" \
               --restore-cmd "bash scripts/dual/e4_redis.sh restore" "${extra[@]}" ${E4_EXTRA:-} 2>&1 | tee -a "$run_dir/E4.log" || status=1
           done
           bash scripts/dual/e4_redis.sh down; $agent/e4_down ;;
      *) echo "unknown part $name" >&2; status=2 ;;
    esac
  done
done
echo "Experiment artifacts: $run_dir"
exit $status
