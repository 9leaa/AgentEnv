#!/bin/bash
# 多档隔离演示：在私有 rootful dockerd（docker-agentenv）上起/停四个 OpenSandbox server。
#   r1 18101 runc     r2 18102 runc     g1 18103 runsc(systrap)     g2 18104 runsc-kvm
#   k1 18105 kata（装好 Kata 之后才能用，见 configs/docker/rootful/kata/INSTALL.md；默认不起）
# 四个 server 共用一个 daemon。停掉一个 gVisor 后端 = 停它的 server，并删掉它那种 runtime 的容器
# （g1、g2 用不同 runtime，这样能区分归属；execd 一起没了，健康检查才会判 dead）。
# 用法：osb.sh start|stop|status [id...]
set -uo pipefail
cd ~/AgentEnv
export DOCKER_HOST=unix:///run/docker-agentenv.sock OPENSANDBOX_INSECURE_SERVER=YES
root=/data/agentenv-ssd/agentenv-sched/pools
declare -A PORT=([r1]=18101 [r2]=18102 [g1]=18103 [g2]=18104 [k1]=18105)
declare -A RT=([r1]=runc [r2]=runc [g1]=runsc [g2]=runsc-kvm [k1]=kata)
declare -A RANGE=([r1]=24000 [r2]=25000 [g1]=26000 [g2]=27000 [k1]=28000)
action=$1; shift
ids=("$@"); [ ${#ids[@]} -eq 0 ] && ids=(r1 r2 g1 g2)
for id in "${ids[@]}"; do
  dir=$root/$id; port=${PORT[$id]}; rt=${RT[$id]}
  case $action in
    start)
      mkdir -p "$dir"
      sed -e "s/^port = .*/port = $port/" \
          -e "s#^path = .*opensandbox.db\"#path = \"$dir/opensandbox.db\"#" \
          -e "s/^port_range_min = .*/port_range_min = ${RANGE[$id]}/" \
          -e "s/^port_range_max = .*/port_range_max = $((RANGE[$id] + 999))/" \
          configs/osb/server.rootless-ssd.toml >"$dir/server.toml"
      if [ "$rt" != runc ]; then
        type=gvisor; [ "$rt" = kata ] && type=kata
        printf '\n[secure_runtime]\ntype = "%s"\ndocker_runtime = "%s"\n' "$type" "$rt" >>"$dir/server.toml"
      fi
      tmux kill-session -t "agentenv-pool-$id" 2>/dev/null
      tmux new-session -d -s "agentenv-pool-$id" \
        "DOCKER_HOST=$DOCKER_HOST OPENSANDBOX_INSECURE_SERVER=YES .venv-osb/bin/opensandbox-server --config $dir/server.toml 2>&1 | tee -a $dir/server.log"
      for _ in $(seq 60); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && break; sleep 1; done
      curl -sf "http://127.0.0.1:$port/health" >/dev/null && echo "$id up on $port ($rt)" || echo "$id FAILED"
      ;;
    stop)
      tmux kill-session -t "agentenv-pool-$id" 2>/dev/null
      pkill -f -- "--config $dir/server.toml" 2>/dev/null
      # 只删这个后端那种 runtime 的沙箱容器和它的 execd 伴生容器（runc 后端只停 server）
      if [ "$rt" != runc ]; then
        for c in $(docker ps -aq --filter label=opensandbox.io/id); do
          [ "$(docker inspect -f '{{.HostConfig.Runtime}}' "$c")" = "$rt" ] && docker rm -f "$c" >/dev/null
        done
      fi
      echo "$id stopped"
      ;;
    status)
      curl -sf "http://127.0.0.1:$port/health" >/dev/null && echo "$id up" || echo "$id down"
      ;;
  esac
done
