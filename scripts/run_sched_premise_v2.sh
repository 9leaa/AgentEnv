set -euo pipefail
cd ~/AgentEnv
set -a; source .env.osb; set +a
tag=sched-premise2-$(date +%s)
export AGENTENV_SCHED_PREFIX="agentenv:sched:$tag" AGENTENV_SCHED_REDIS_URL=redis://127.0.0.1:6390/0
d=/data/agentenv-ssd/agentenv-sched
PYTHONPATH=.:$d/s1-python .venv-osb/bin/python -u scripts/run_sched_service.py --backend 1=127.0.0.1:18091 --recover --execution-timeout 8 >"$d/$tag-service.log" 2>&1 &
svc=$!
trap "kill -TERM $svc 2>/dev/null || true; wait $svc || true" EXIT
sleep 5
PYTHONPATH=. third_party/verl/.venv/bin/python -u scripts/sched_premise_v2.py "$@" 2>"$d/$tag-stderr.log" | tee "$d/$tag.jsonl"
echo "done $tag"
