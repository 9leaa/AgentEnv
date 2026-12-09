# 私有 rootful dockerd（docker-agentenv）安装与回滚

需要 sudo 的步骤由 负责人执行；其余由 Claude 做。配置文件在本目录，安装时复制到 /etc，
这样 root 运行的 dockerd 不读 zcj 可写的文件。

## 安装（sudo）

    sudo install -m 755 ~/AgentEnv/bin/runsc /usr/local/bin/runsc
    sudo install -d -m 755 /etc/docker-agentenv
    sudo install -m 644 ~/AgentEnv/configs/docker/rootful/daemon.json /etc/docker-agentenv/daemon.json
    sudo install -m 644 ~/AgentEnv/configs/docker/rootful/docker-agentenv.service /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl start docker-agentenv

不 enable：机器重启后不会自动起，需要时再 start。

## 使用

    DOCKER_HOST=unix:///run/docker-agentenv.sock docker info

## 回滚（sudo）

    sudo systemctl stop docker-agentenv
    sudo rm /etc/systemd/system/docker-agentenv.service
    sudo rm -r /etc/docker-agentenv
    sudo systemctl daemon-reload

数据目录 /data/agentenv-ssd/docker-rootful 归 root，需要时 `sudo rm -r` 单独删。
/usr/local/bin/runsc 如不再需要也可删除。

## 实际安装（2026-12-09 10:12）

- 负责人安装时在 daemon.json 里加了 `containerd-namespace: agentenv` 和 `containerd-plugins-namespace: agentenv-plugins`，本目录的 daemon.json 已同步成装上的版本。
- 进程列表里没有 docker-agentenv 自己的 containerd：它连的是系统 containerd（`/run/containerd/containerd.sock`，PID 1697），靠独立的 namespace 和系统 Docker 的 `moby` 分开。namespace 列表要 root 才能看，我没有核对。
- 所以 Kata 的 shim 会由系统 containerd 启动，`/usr/local/bin/containerd-shim-kata-v2` 要在系统 containerd 的 PATH 里。
