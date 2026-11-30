#!/bin/bash -i
# 以 zcj 身份启动 rootless dockerd，数据放 SSD。在 tmux agentenv-rdocker 里运行。
export XDG_RUNTIME_DIR=/run/user/$(id -u)
export PATH=/usr/bin:$PATH
mkdir -p /data/agentenv-ssd/docker
exec ~/AgentEnv/bin/dockerd-rootless.sh \
  --data-root /data/agentenv-ssd/docker \
  --host unix://$XDG_RUNTIME_DIR/docker.sock \
  2>&1 | tee -a /data/agentenv-ssd/dockerd-rootless.log
