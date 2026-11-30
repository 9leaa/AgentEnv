#!/usr/bin/env bash
# 删掉自己残留的沙箱（label owner=agentenv），走 OSB server 的 DELETE 接口。
# 用法：bash scripts/d13/cleanup.sh hdd|ssd
set -u
cd ~/AgentEnv && source .env.osb
case "${1:-}" in
  hdd) PORT=18090; DH="" ;;
  ssd) PORT=18091; DH="unix:///run/user/$(id -u)/docker.sock" ;;
  *) echo "usage: $0 hdd|ssd"; exit 1 ;;
esac
ids=$(DOCKER_HOST=${DH:-unix:///var/run/docker.sock} docker ps -a --filter label=owner=agentenv --format '{{.Label "opensandbox.io/id"}}')
n=0
for id in $ids; do
  code=$(curl -s -o /dev/null -w '%{http_code}' -X DELETE -H "OPEN-SANDBOX-API-KEY: $OPEN_SANDBOX_API_KEY" "http://127.0.0.1:$PORT/v1/sandboxes/$id")
  echo "$id $code"; n=$((n+1))
done
echo "deleted_requests=$n remaining=$(DOCKER_HOST=${DH:-unix:///var/run/docker.sock} docker ps -aq --filter label=owner=agentenv | wc -l)"
