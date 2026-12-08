#!/usr/bin/env bash
# Keep the reverse tunnel to 406 up: reconnect 1 s after any disconnect.
# While $STATE/tunnel.pause exists the loop stays disconnected (used by mac_fault.sh cut_tunnel).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# $STATE/tunnel.offset (E3 weak-network runs) shifts the 406-side ports of the server and sandbox
# range by that amount, so Toxiproxy on 406 can listen on the original ports and add toxics.
# The file is read at every reconnect.
forwards() {
  local offset=0 port
  [[ -f "$STATE/tunnel.offset" ]] && offset=$(cat "$STATE/tunnel.offset")
  args=(-N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 -o ServerAliveCountMax=3
        -R "127.0.0.1:$((OSB_PORT + offset)):127.0.0.1:$OSB_PORT" -R "127.0.0.1:$AGENT_PORT:127.0.0.1:$AGENT_PORT")
  for ((port = SANDBOX_PORT_MIN; port <= SANDBOX_PORT_MAX; port++)); do
    args+=(-R "127.0.0.1:$((port + offset)):127.0.0.1:$port")
  done
  # E4: 406 master/Sentinels reachable on the Mac, Mac replica/Sentinel reachable on 406.
  if [[ -f "$STATE/tunnel.e4" ]]; then
    args+=(-L 127.0.0.1:6394:127.0.0.1:6394 -L 127.0.0.1:26391:127.0.0.1:26391 -L 127.0.0.1:26392:127.0.0.1:26392
           -R 127.0.0.1:16395:127.0.0.1:16395 -R 127.0.0.1:26393:127.0.0.1:26393)
  fi
  echo "offset=$offset e4=$([[ -f "$STATE/tunnel.e4" ]] && echo on || echo off)"
}

trap 'kill "$(cat "$STATE/tunnel-ssh.pid" 2>/dev/null)" 2>/dev/null; exit 0' TERM INT
while true; do
  if [[ -f "$STATE/tunnel.pause" ]]; then
    sleep 0.2
    continue
  fi
  echo "connect $(utc_ms) $(forwards)"
  forwards >/dev/null
  ssh "${args[@]}" "$REMOTE" </dev/null &
  echo $! >"$STATE/tunnel-ssh.pid"
  wait $!
  rc=$?
  echo "disconnect $(utc_ms) rc=$rc"
  sleep 1
done
