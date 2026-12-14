#!/usr/bin/env bash
# Stop the Mac backend: delete leftover agentenv sandboxes through the server DELETE API,
# then stop the tunnel loop, the fault agent and the server.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if local_health; then
  (cd "$ROOT" && noproxy bash -c 'source .env.osb-mac; exec .venv-osb-mac/bin/python - "$1"' _ "$OSB_PORT" <<'EOF'
import json, os, sys, urllib.parse, urllib.request
base = f"http://127.0.0.1:{sys.argv[1]}/v1/sandboxes"
headers = {"OPEN-SANDBOX-API-KEY": os.environ["OPEN_SANDBOX_API_KEY"]}
def call(method, url):
    with urllib.request.urlopen(urllib.request.Request(url, method=method, headers=headers), timeout=30) as answer:
        body = answer.read()
        return json.loads(body) if body else None
for purpose in ("agentenv-sched", "agentenv-dual-probe"):
    query = urllib.parse.urlencode({"metadata": f"purpose={purpose}", "pageSize": 200})
    for item in call("GET", f"{base}?{query}").get("items", []):
        call("DELETE", f"{base}/{item['id']}")
        print(f"deleted {item['id']} ({purpose})")
EOF
  )
fi

server_pid >"$STATE/server.pid"
for name in tunnel agent server; do
  if alive "$STATE/$name.pid"; then
    kill "$(cat "$STATE/$name.pid")"
    echo "stopped $name (pid $(cat "$STATE/$name.pid"))"
  fi
  rm -f "$STATE/$name.pid"
done
rm -f "$STATE/tunnel.pause"
