#!/bin/bash
# 阶段 3：绕开 OpenSandbox，直接并发 docker create + docker start，同时记录 CPU 与 sda 磁盘状态。
# 用法：bash d11_docker_direct.sh <输出目录>   （容器名 agentenv-d11-*，带 owner=agentenv 标签，每轮删干净）
set -u
OUT=${1:-artifacts/d11/docker_direct}; mkdir -p "$OUT"; : > "$OUT/timing.txt"
IMG=python:3.12-slim

one() {   # $1=c $2=round $3=序号
  local t0 t1 t2 id
  t0=$(date +%s.%N)
  id=$(docker create --label owner=agentenv --name "agentenv-d11-$1-$2-$3" "$IMG" sleep 120)
  t1=$(date +%s.%N)
  docker start "$id" >/dev/null
  t2=$(date +%s.%N)
  echo "$1 $2 $(echo "$t1-$t0" | bc) $(echo "$t2-$t1" | bc)" >> "$OUT/timing.txt"   # c round create_s start_s
}

iostat -x -d sda 1 > "$OUT/iostat.txt" & IOSTAT=$!
vmstat 1 > "$OUT/vmstat.txt" & VMSTAT=$!
for c in 1 2 4 8; do
  for r in 1 2 3; do
    pids=()
    for i in $(seq 1 "$c"); do one "$c" "$r" "$i" & pids+=($!); done
    wait "${pids[@]}"           # 只等这一轮的 c 个；不带参数的 wait 会把后台的 iostat/vmstat 也等进去，永远等不完
    docker rm -f $(docker ps -aq --filter "name=agentenv-d11-$c-$r-") >/dev/null
    echo "$(date +%s) c=$c round=$r done" >> "$OUT/marks.txt"
  done
done
kill "$IOSTAT" "$VMSTAT"
echo "残留容器数: $(docker ps -a --filter label=owner=agentenv -q | wc -l)"
