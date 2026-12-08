# Shared settings for the Mac side of the dual-node (Mac + 406) scheduler setup.
# Sourced by mac_up.sh, mac_down.sh, mac_fault.sh and tunnel_loop.sh. macOS bash 3.2 compatible.

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
STATE=${AGENTENV_DUAL_STATE:-$HOME/.local/share/agentenv-osb-mac}
REMOTE=${AGENTENV_DUAL_REMOTE:-406-campus}
OSB_PORT=18195          # Mac OpenSandbox server, forwarded to the same port on 406
AGENT_PORT=18196        # Mac fault agent, forwarded to the same port on 406
SANDBOX_PORT_MIN=24000  # must match configs/osb/mac/server.toml
SANDBOX_PORT_MAX=24100
OSB_CONFIG=$ROOT/configs/osb/mac/server.toml
MAC_DOCKER_HOST=unix://$HOME/.docker/run/docker.sock
mkdir -p "$STATE"

now_ms() { perl -MTime::HiRes=time -e 'printf "%d\n", time * 1000'; }
utc_ms() { perl -MTime::HiRes=time -MPOSIX=strftime -e '$t = time; printf "%s.%03dZ\n", strftime("%Y-%m-%dT%H:%M:%S", gmtime $t), ($t - int $t) * 1000'; }

alive() { [[ -f "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null; }

# Run a command with no proxy variables: the Mac has a system proxy on 7897 and
# every address here is loopback.
noproxy() {
  env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy NO_PROXY='*' no_proxy='*' "$@"
}

local_health() { curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$OSB_PORT/health" >/dev/null 2>&1; }

# PID of whatever listens on the server port. The pid of the nohup wrapper is not reliable
# (the launcher chain can fork), so the listener is the source of truth.
server_pid() { lsof -tiTCP:"$OSB_PORT" -sTCP:LISTEN 2>/dev/null | head -1 || true; }

# Start a long-lived process in its own session (so killing the caller's process group, e.g. a
# stopped tool call, does not take it down). Usage: detach <log> <pidfile> <cmd...>
detach() {
  local log=$1 pidfile=$2; shift 2
  /usr/bin/python3 -c 'import os, subprocess, sys
log = open(sys.argv[1], "ab")
proc = subprocess.Popen(sys.argv[3:], stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
open(sys.argv[2], "w").write(f"{proc.pid}\n")' "$log" "$pidfile" "$@"
}

start_server() {
  local pid
  pid=$(server_pid)
  if [[ -n "$pid" ]]; then echo "$pid" >"$STATE/server.pid"; return; fi
  (cd "$ROOT" && detach "$STATE/server.log" "$STATE/server.pid" \
    env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy \
    NO_PROXY='*' no_proxy='*' DOCKER_HOST="$MAC_DOCKER_HOST" \
    bash -c 'source .env.osb-mac; exec .venv-osb-mac/bin/opensandbox-server --config "$1"' _ "$OSB_CONFIG")
  local i
  for ((i = 0; i < 30; i++)); do
    if local_health; then server_pid >"$STATE/server.pid"; return; fi
    sleep 1
  done
  echo "OpenSandbox did not become healthy; see $STATE/server.log" >&2
  return 1
}
