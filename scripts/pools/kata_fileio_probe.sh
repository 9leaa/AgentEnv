#!/bin/bash
# Kata 文件 IO 慢的原因：同一 FILEIO 代码，在默认 /tmp（容器根文件系统）和 --tmpfs /tmp 下对比
export DOCKER_HOST=unix:///run/docker-agentenv.sock
out=${1:-$HOME/AgentEnv/artifacts/iso/kata-fileio-1209.jsonl}; : >"$out"
CODE='import os,time,sys;d=sys.argv[1];os.makedirs(d,exist_ok=True);b=b"x"*4096;t=time.perf_counter()
for i in range(2000):
  p=f"{d}/{i}"
  with open(p,"wb") as f: f.write(b)
  with open(p,"rb") as f: f.read()
  os.unlink(p)
print(time.perf_counter()-t)'
for rep in $(seq 10); do
  for rt in runc kata; do
    for mode in rootfs tmpfs; do
      extra=(); [ $mode = tmpfs ] && extra=(--tmpfs /tmp:rw,size=64m)
      cid=$(docker run -d --runtime $rt "${extra[@]}" python:3.12-slim sleep 300)
      fs=$(docker exec $cid sh -c "stat -f -c %T /tmp")
      v=$(docker exec $cid python3 -c "$CODE" /tmp/b)
      docker rm -f $cid >/dev/null
      echo "{\"rep\":$rep,\"runtime\":\"$rt\",\"mode\":\"$mode\",\"fstype\":\"$fs\",\"fileio_s\":$v}" | tee -a "$out"
    done
  done
done
