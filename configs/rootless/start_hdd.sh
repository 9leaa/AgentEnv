#!/bin/bash -i
# 以 zcj 身份启动 rootless dockerd，数据放 SSD。在 tmux agentenv-rdocker 里运行。
export XDG_RUNTIME_DIR=/run/user/$(id -u)
export PATH=/usr/bin:$PATH
mkdir -p /home/zcj/agentenv-rootless-hdd/docker
exec ~/AgentEnv/bin/dockerd-rootless.sh \
  --data-root /home/zcj/agentenv-rootless-hdd/docker \
  --host unix://$XDG_RUNTIME_DIR/docker.sock \
  2>&1 | tee -a /home/zcj/agentenv-rootless-hdd/dockerd-rootless.log
