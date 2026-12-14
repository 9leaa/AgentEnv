#!/usr/bin/env bash
# Start the Mac backend for the dual-node setup: OpenSandbox server, fault agent and the
# self-reconnecting reverse tunnel to 406. Idempotent. Ends with local and remote health checks.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

start_server

if ! alive "$STATE/agent.pid"; then
  detach "$STATE/agent.log" "$STATE/agent.pid" "$ROOT/.venv-osb-mac/bin/python" "$ROOT/scripts/dual/fault_agent.py" "$AGENT_PORT"
fi

rm -f "$STATE/tunnel.pause"
if ! alive "$STATE/tunnel.pid"; then
  detach "$STATE/tunnel.log" "$STATE/tunnel.pid" bash "$ROOT/scripts/dual/tunnel_loop.sh"
fi

remote_health() {
  ssh -o BatchMode=yes "$REMOTE" "curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:$OSB_PORT/health \
    && curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:$AGENT_PORT/ping" >/dev/null 2>&1
}
for ((i = 0; i < 20; i++)); do
  if remote_health; then break; fi
  sleep 1
done
local_health && echo "Mac OpenSandbox 127.0.0.1:$OSB_PORT healthy (pid $(cat "$STATE/server.pid"))"
remote_health && echo "406 sees 127.0.0.1:$OSB_PORT and fault agent :$AGENT_PORT through the tunnel (loop pid $(cat "$STATE/tunnel.pid"))"
