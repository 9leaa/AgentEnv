#!/bin/bash
# 测试用第二个 rootless dockerd（gVisor），与 agentenv-rdocker 实例完全分开
export XDG_RUNTIME_DIR=/run/user/1003
export DOCKERD_ROOTLESS_ROOTLESSKIT_STATE_DIR=/run/user/1003/dockerd-rootless-gv
export PATH=/home/zcj/AgentEnv/bin:/usr/bin:/usr/sbin:/bin:/sbin:$PATH
exec /home/zcj/AgentEnv/bin/dockerd-rootless.sh \
  --config-file /home/zcj/AgentEnv/configs/docker/daemon-gv.json \
  --data-root /data/agentenv-ssd/docker-gv \
  --exec-root /run/user/1003/docker-gv \
  --pidfile /run/user/1003/docker-gv.pid \
  --host unix:///run/user/1003/docker-gv.sock \
  2>&1 | tee -a /data/agentenv-ssd/dockerd-rootless-gv.log
