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
