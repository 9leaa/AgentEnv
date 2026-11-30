#!/usr/bin/env bash
# P3c：SSD 上核对 TTL 回收。$1 = 输出目录。需要已 source .env.osb 和 lib.sh
set -u
O=$1; mkdir -p $O
DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock docker events --filter label=owner=agentenv \
  --format '{{.TimeNano}} {{.Action}} {{index .Actor.Attributes "opensandbox.io/id"}} {{index .Actor.Attributes "opensandbox.io/expires-at"}} {{.Actor.Attributes.exitCode}}' > $O/docker_events.txt 2>&1 & EV=$!
PYTHONPATH=. third_party/verl/.venv/bin/python daily_test/d13_ttl_check.py 127.0.0.1:18091 > $O/ttl.jsonl 2>$O/ttl.stderr
sleep 2; kill $EV; wait $EV 2>/dev/null
echo "$(date -Is) P3c ttl check done: $(wc -l < $O/ttl.jsonl) sandboxes" >> ${PROG:-/dev/null}
