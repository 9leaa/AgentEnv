#!/usr/bin/env bash
# D13 步骤 1：机械盘（18090）A 组 N=16 复现 D12 崩溃，同时采集 server 日志区间、docker events、iostat、负载
set -u
cd ~/AgentEnv && source .env.osb
export PYTHONPATH=.
O=artifacts/d13/step1_hdd_a_n16
mkdir -p $O
SLOG=artifacts/osb/server.log
echo "server_log_start_line=$(( $(wc -l < $SLOG) + 1 ))" > $O/meta.txt
date -Is >> $O/meta.txt
docker ps -a --filter label=owner=agentenv -q | wc -l | sed 's/^/leftover_before=/' >> $O/meta.txt
docker events --filter label=owner=agentenv --format '{{.TimeNano}} {{.Type}} {{.Action}} {{index .Actor.Attributes "opensandbox.io/id"}} {{.Actor.Attributes.exitCode}}' > $O/docker_events.txt 2>&1 & EV=$!
iostat -x -t sda 1 > $O/iostat.txt 2>&1 & IO=$!
( while true; do echo "$(date +%T) $(cat /proc/loadavg)"; sleep 2; done ) > $O/loadavg.txt & LA=$!
third_party/verl/.venv/bin/python agentenv_bench/run_bench.py --group A --seed 0 --domain 127.0.0.1:18090 --n 16 --out $O > $O/run.log 2>&1
echo "bench_exit=$?" >> $O/meta.txt
date -Is >> $O/meta.txt
# 给 server 那边已发出的 create 30 s 收尾，再停采集
sleep 60
echo "server_log_end_line=$(wc -l < $SLOG)" >> $O/meta.txt
docker ps -a --filter label=owner=agentenv -q | wc -l | sed 's/^/leftover_after_60s=/' >> $O/meta.txt
kill $EV $IO $LA
sed -n "$(grep server_log_start_line $O/meta.txt | cut -d= -f2),\$p" $SLOG > $O/server_log_slice.txt
echo DONE >> $O/meta.txt
