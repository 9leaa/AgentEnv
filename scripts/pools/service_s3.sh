#!/bin/bash
# 服务形态的分池：同一份 M3 负载（gVisor 慢且令牌满、runc 快），比较两种 worker 布局。
#   both      4 个 worker，每个都读两个池（--pool runc+lim --pool gvisor+lim --workers 4）
#   per_pool  每个池 2 个 worker、1 个 reclaimer（--pool-workers runc+lim=2 --pool-workers gvisor+lim=2）
# 后端由 scripts/pools/osb.sh 起好。用法：service_s3.sh [repeats]（在 pools-dev 目录下运行）
set -uo pipefail
repeats=${1:-2}
D=/data/agentenv-ssd/agentenv-sched/pools-dev
out=~/AgentEnv/artifacts/pools/service
mkdir -p "$out"
PY="$HOME/AgentEnv/.venv-osb/bin/python -u"
export PYTHONPATH=$D:/data/agentenv-ssd/agentenv-sched/s1-python
common=(--backend r1=127.0.0.1:18101 --backend r2=127.0.0.1:18102 --backend g1=127.0.0.1:18103 --backend g2=127.0.0.1:18104
        --capability r1:iso=runc,lim=1 --capability r2:iso=runc,lim=1
        --capability g1:iso=gvisor,platform=systrap,lim=1 --capability g2:iso=gvisor,platform=kvm,lim=1
        --token-limit g1=1 --token-limit g2=1 --recover)
cd "$D"
for rep in $(seq "$repeats"); do
  for label in both per_pool; do
    prefix="agentenv:sched:svc:$label:$rep:$RANDOM"
    if [ "$label" = both ]; then layout=(--pool runc+lim --pool gvisor+lim --workers 4)
    else layout=(--pool-workers runc+lim=2 --pool-workers gvisor+lim=2); fi
    $PY scripts/run_sched_service.py --prefix "$prefix" "${common[@]}" "${layout[@]}" >"$out/svc-$label-$rep.log" 2>&1 &
    svc=$!
    sleep 3
    $PY scripts/sched_pools_demo.py --scenario S3 --prefix "$prefix" --label "$label" >>"$out/s3.json" 2>"$out/s3-$label-$rep.err"
    echo "rep $rep $label exit $?"
    kill -INT $svc; wait $svc
  done
done
echo DONE
