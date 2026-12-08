#!/usr/bin/env bash
# Run on 406. Same service setup as scripts/run_sched_matrix.sh (Redis 6393 AOF, Toxiproxy 18474,
# backends 2/3) plus backend 4 = the Mac OpenSandbox reached through the reverse tunnel (127.0.0.1:18195).
# Faults on the Mac are fired through the Mac fault agent forwarded to 127.0.0.1:18196.
#   bash scripts/dual/run_dual_matrix.sh                 # E0, then E1-a and E1-b x3
#   bash scripts/dual/run_dual_matrix.sh E0|E1a|E1b      # one part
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
repeats=${REPEATS:-3}
agent="curl --noproxy '*' -fsS --max-time 60 -X POST http://127.0.0.1:18196/fault"
common=(--extra-domain 4=127.0.0.1:18195 --trajectories "$trajectories")

curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:18195/health >/dev/null || {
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
chaos() { .venv-osb/bin/python -u scripts/sched_chaos.py "${common[@]}" "$@"; }
status=0
for part in "${@:-E0 E1a E1b}"; do
  for name in $part; do
    case "$name" in
      E0)  chaos --scenario C0 --repeats 1 2>&1 | tee "$run_dir/E0.log" || status=1 ;;
      E1a) chaos --scenario M_E1 --repeats "$repeats" --keep-going --fault-backend 4 --fault-at 1.0 \
             --fault-cmd "$agent/kill_server" --restore-cmd "$agent/restore" 2>&1 | tee "$run_dir/E1a.log" || status=1 ;;
      E1b) chaos --scenario M_E1 --repeats "$repeats" --keep-going --fault-backend 4 --fault-at 1.0 \
             --fault-cmd "$agent/stop_docker" --restore-cmd "$agent/restore" 2>&1 | tee "$run_dir/E1b.log" || status=1 ;;
      *) echo "unknown part $name" >&2; status=2 ;;
    esac
  done
done
echo "Experiment artifacts: $run_dir"
exit $status
