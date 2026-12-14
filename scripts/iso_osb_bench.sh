#!/bin/bash
# 亮点④ OpenSandbox 级：在 18092 上依次用 runc / runsc / runsc-kvm 三份配置起 server 并跑 iso_osb_bench.py。
# 需要 docker-gv（bin/start-rdocker-gv.sh）在一个带 kvm 组的会话里运行。
set -euo pipefail
cd ~/AgentEnv
out=${1:-artifacts/iso/osb}
mkdir -p "$out" /data/agentenv-ssd/osb-gv
base=configs/osb/server.rootless-ssd-gvisor.toml
export DOCKER_HOST=unix:///run/user/1003/docker-gv.sock OPENSANDBOX_INSECURE_SERVER=YES
for label in runc runsc runsc-kvm; do
  cfg="$out/server-$label.toml"
  # 去掉原有 [secure_runtime] 段（在文件末尾），按 label 重新写
  sed '/^# 亮点3 gVisor 冒烟/,$d' "$base" >"$cfg"
  if [ "$label" != runc ]; then
    printf '[secure_runtime]\ntype = "gvisor"\ndocker_runtime = "%s"\n' "$label" >>"$cfg"
  fi
  .venv-osb/bin/opensandbox-server --config "$cfg" >"$out/server-$label.log" 2>&1 &
  srv=$!
  for _ in $(seq 60); do curl -sf http://127.0.0.1:18092/health >/dev/null 2>&1 && break; sleep 1; done
  .venv-osb/bin/python -u scripts/iso_osb_bench.py --port 18092 --label "$label" --out "$out" || true
  kill -TERM $srv; wait $srv || true
  sleep 2
done
echo done
