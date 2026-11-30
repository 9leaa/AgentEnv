#!/usr/bin/env bash
# 2026-11-26 overload probe v2 (no GPU): same capped OpenSandbox server as run_d25_overload.sh (own server on 18092,
# rootless SSD docker, uvicorn connection cap 8), SDK metrics reporting off for every arm, 64 trajectories x 2 calls.
# New arms: token_scope="all" (create + endpoint + run + delete all take a token), with and without the SDK pool.
# Run in tmux agentenv-d26-probe:  bash scripts/run_d26_overload_probe.sh
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/d26-overload-probe"
py="$root/third_party/verl/.venv/bin/python"
DH=unix:///run/user/$(id -u)/docker.sock
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9
status() { printf '%s\n' "$*" > "$out/STATUS"; echo "$(date +%F' '%T) $*" >> "$out/progress.log"; }
clean() { bash scripts/d13/cleanup.sh ssd > /dev/null 2>&1 || true; }
stop_server() { tmux kill-session -t agentenv-osb-limited 2>/dev/null || true; sleep 3; }
trap 'status "FAILED line=$LINENO"; stop_server' ERR
cap=8
sed -e 's/^port = 18091/port = 18092/' \
    -e 's#^path = "/data/agentenv-ssd/osb/opensandbox.db"#path = "/data/agentenv-ssd/osb/opensandbox-limited.db"#' \
    -e "s/^max_sandbox_timeout_seconds = 3600/max_sandbox_timeout_seconds = 3600\nlimit_concurrency = $cap/" \
    configs/osb/server.rootless-ssd.toml > "$out/server-limited-$cap.toml"
grep -q "^limit_concurrency = $cap$" "$out/server-limited-$cap.toml"
set -a; source .env.osb; set +a
export PYTHONPATH="$root" OPENSANDBOX_DISABLE_METRICS=1

run_probe() {   # $1 variant, $2 tokens; fresh server for every probe so no backlog carries over
    stop_server
    clean
    tmux new-session -d -s agentenv-osb-limited \
        "cd $root && source .env.osb && export DOCKER_HOST=$DH && .venv-osb/bin/opensandbox-server --config $out/server-limited-$cap.toml 2>&1 | tee -a $out/server-$1-t$2.log"
    for _ in $(seq 1 60); do curl -s -m 2 127.0.0.1:18092/health | grep -q healthy && break; sleep 2; done
    status "PROBING $1 tokens=$2"
    "$py" scripts/probe_d25_overload.py 127.0.0.1:18092 "$1" 64 "$2" "$out/$1-t$2.json" >> "$out/probe.log" 2>&1
}

run_probe direct 0
run_probe pool 0
run_probe layer 4
for t in 2 4 6; do
    run_probe layer-all "$t"
    run_probe layer-all-nopool "$t"
done
stop_server
clean
status "DONE"
