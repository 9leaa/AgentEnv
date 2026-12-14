# Kata（microVM 档）安装准备

状态：负责人03:04Z 同意下载；12:39 下载完成（经 406 上的代理续传），sha256 校验 OK。带 sudo 的步骤由 负责人执行。

## 已核实（2026-12-09）

- 406：Ubuntu 24.04.3，内核 6.8.0-142，VT-x（56 个逻辑核心带 vmx），`/dev/kvm`、`/dev/vhost-vsock`、`/dev/vhost-net`
  都在（root:kvm 660），kvm_intel 已加载，nested=Y。containerd 2.2.1，Docker 29.1.3。
- Ubuntu 24.04 的 apt 源里没有 kata-containers 包。
- 最新发布版是 4.4.0（2026-11-17），见 GitHub API `releases/latest`：
  - `kata-static-4.4.0-amd64.tar.zst`，998.4 MiB，sha256 `ccbc0cbc591089d0c57012b78da64b23ef43e0bac0f869dc7bfebe8588c33986`
  - `kata-go-static-4.4.0-amd64.tar.zst`，1290.4 MiB，sha256 `240723fd052e538acf2c95a0126abda77d41078702a65783ebc2967f4829a0d6`
  - 发布页没有单独的校验文件；上面的 sha256 是 GitHub API 资产的 `digest` 字段。
- Kata 4.4.0 的安装文档（`docs/install/README.md`）只写 Kubernetes（kata-deploy Helm chart），
  `docs/install/container-manager/` 下只有 containerd，没有 Docker 的说明。
- OpenSandbox 1.2.0 的 Docker 模式支持 `secure_runtime.type = "kata"`，按 `docker_runtime` 指定的 OCI runtime 名
  （`config.py:1262-1310`，`runtime_resolver.py:53`）。
- OpenSandbox 拒绝在 gVisor 上用 networkPolicy（egress sidecar 要 nftables，gVisor 不支持），提示改用 kata
  （`services/validators.py:625-635`）。所以 gVisor 后端要声明 `net=0`；Kata 档有可能补上 `net=1`。

## 下载后核实（2026-12-09 12:40）

- 包内 173 个条目，全部在 `./opt/kata/` 下，属主 root。版本文件 `opt/kata/VERSION` 为 4.4.0。
- shim 只有 Rust 版：`/opt/kata/runtime-rs/bin/containerd-shim-kata-v2`。没有 Go runtime，也没有 kata-runtime / kata-ctl 检查工具（它们在 kata-tools-static 包里）。
- VMM：qemu-system-x86_64（另有 no-shared-fs、tdx、snp 变体）、cloud-hypervisor、openvmm；dragonball 内置在 shim 里。
- shim 的默认配置查找顺序（从二进制字符串看到）：`KATA_CONF_FILE` 环境变量，然后依次是 `/etc/kata-containers/runtime-rs/configuration.toml`、`/usr/share/defaults/kata-containers/runtime-rs/configuration.toml`、`/opt/kata/share/defaults/kata-containers/runtime-rs/configuration.toml`。最后一个是符号链接，指向 `configuration-qemu-runtime-rs.toml`，所以 daemon.json 不需要再写 ConfigPath，已经删掉。
- `/opt/kata/share/defaults/kata-containers/configuration.toml` 指向 Go 版的 `configuration-qemu.toml`，但包里没有那个文件，是个断链。不影响 runtime-rs。
- QEMU runtime-rs 配置：`default_vcpus = 1`，`default_memory = 2048`（MiB），`shared_fs = "virtio-fs"`，`internetworking_model = "tcfilter"`，`sandbox_cgroup_only = true`，`static_sandbox_resource_mgmt = true`。guest 内核是 6.18.62，rootfs 是 Ubuntu 镜像。

## 假设，未验证（下载前写的，部分已由上一节回答）

- 假设：`kata-static` 解压后是 `./opt/kata/...`，带 `bin/containerd-shim-kata-v2` 和
  `share/defaults/kata-containers/configuration-qemu.toml`；依据：kata 过去的 static 包布局；验证：下载后 `tar -tf | head`，在 sudo 解压前先看。
- 假设：`kata-static` 是 Rust 的 runtime-rs、`kata-go-static` 是 Go 的 runtime；依据：两个包名和发布说明里 runtime-rs 的条目；验证：解压列表里看 shim 和配置文件名。
- 假设：Docker 29 用 `runtimeType: io.containerd.kata.v2` 加 `options.ConfigPath` 能跑 Kata；依据：Docker 23 起支持 shim v2 runtime 和 options；验证：`docker run --runtime kata busybox uname -r`，应看到 Kata 的 guest 内核版本。
- 假设：私有 daemon 的 iptables=false 不影响 Kata 的网络（Kata 用 tc 把容器 veth 接到 VM 的 tap）；验证：在 Kata 容器里 ping 10.213.0.1，并通过 OSB 拿到 execd 端口。

## 步骤

1. 下载（zcj，不需要 sudo；**要 负责人同意**）：

       mkdir -p /data/agentenv-ssd/downloads/kata && cd /data/agentenv-ssd/downloads/kata
       curl -fL -O https://github.com/kata-containers/kata-containers/releases/download/4.4.0/kata-static-4.4.0-amd64.tar.zst
       echo "ccbc0cbc591089d0c57012b78da64b23ef43e0bac0f869dc7bfebe8588c33986  kata-static-4.4.0-amd64.tar.zst" | sha256sum -c
       tar --zstd -tf kata-static-4.4.0-amd64.tar.zst | head -50

2. 安装（**负责人执行 sudo**）：

       sudo tar --zstd -xf /data/agentenv-ssd/downloads/kata/kata-static-4.4.0-amd64.tar.zst -C /
       sudo ln -sf /opt/kata/runtime-rs/bin/containerd-shim-kata-v2 /usr/local/bin/containerd-shim-kata-v2
       sudo install -m 644 ~/AgentEnv/configs/docker/rootful/kata/daemon.json /etc/docker-agentenv/daemon.json
       sudo systemctl restart docker-agentenv

   重启 docker-agentenv 会停掉上面正在跑的容器（目前只有演示用的沙箱，没有别人的）。

3. 检查（zcj）：

       DOCKER_HOST=unix:///run/docker-agentenv.sock docker run --rm --runtime kata busybox uname -r
       bash ~/AgentEnv/scripts/pools/osb.sh start k1

## 回滚（sudo）

    sudo install -m 644 ~/AgentEnv/configs/docker/rootful/daemon.json /etc/docker-agentenv/daemon.json
    sudo systemctl restart docker-agentenv
    sudo rm /usr/local/bin/containerd-shim-kata-v2
    sudo rm -r /opt/kata
