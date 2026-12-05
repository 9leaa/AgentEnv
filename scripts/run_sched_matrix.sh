#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .env.osb
sched_dir=/data/agentenv-ssd/agentenv-sched
export PYTHONPATH=.:$sched_dir/s1-python
export AGENTENV_SCHED_EXECD_IMAGE=${AGENTENV_SCHED_EXECD_IMAGE:-sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/execd:release-1.3.0}
docker=(docker --host unix:///var/run/docker.sock)
redis_container=agentenv-sched-redis-s8
proxy_session=agentenv-sched-toxiproxy-s8
proxy_bin="$sched_dir/bin/toxiproxy-server-2.13.0"
test -x "$proxy_bin"
ss -H -ltn | awk '$4 ~ /:(6393|18474|18476|16393)$/ { print; busy=1 } END { exit busy }'
if tmux has-session -t "=$proxy_session" 2>/dev/null; then
    echo "Existing $proxy_session session. Check the current experiment." >&2
    exit 1
fi
run_dir=$(mktemp -d "$sched_dir/s8-matrix-XXXXXX")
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
if [[ "$#" == 0 ]]; then
    .venv-osb/bin/python -u scripts/sched_chaos.py --scenario C0 2>&1 | tee "$run_dir/control.log" || true
    set -- --scenario C1 C2 C3 C4 C5 C6 --repeats 3 --keep-going
fi
.venv-osb/bin/python -u scripts/sched_chaos.py "$@" 2>&1 | tee "$run_dir/matrix.log"
