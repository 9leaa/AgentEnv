#!/usr/bin/env bash
# Keep the reverse tunnel to 406 up: reconnect 1 s after any disconnect.
# While $STATE/tunnel.pause exists the loop stays disconnected (used by mac_fault.sh cut_tunnel).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

args=(-N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=3
      -R "127.0.0.1:$OSB_PORT:127.0.0.1:$OSB_PORT" -R "127.0.0.1:$AGENT_PORT:127.0.0.1:$AGENT_PORT")
for ((port = SANDBOX_PORT_MIN; port <= SANDBOX_PORT_MAX; port++)); do
  args+=(-R "127.0.0.1:$port:127.0.0.1:$port")
done

trap 'kill "$(cat "$STATE/tunnel-ssh.pid" 2>/dev/null)" 2>/dev/null; exit 0' TERM INT
while true; do
  if [[ -f "$STATE/tunnel.pause" ]]; then
    sleep 0.2
    continue
  fi
  echo "connect $(utc_ms)"
  ssh "${args[@]}" "$REMOTE" </dev/null &
  echo $! >"$STATE/tunnel-ssh.pid"
  wait $!
  rc=$?
  echo "disconnect $(utc_ms) rc=$rc"
  sleep 1
done
