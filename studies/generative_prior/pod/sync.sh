#!/bin/bash
# usage: sync.sh <name>   pull /app/outputs (metrics, arm checkpoints, DICOM) to /data/ctrate_pipeline/generative/outputs and show the last log lines
NAME=$1; cd "$(dirname "$0")"; read ip port < $NAME.ssh; K="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -i $HOME/.runpod/ssh/runpodctl-ssh-key"
mkdir -p ../outputs; rsync -a -e "ssh $K -p $port" "root@$ip:/app/outputs*" ../ 2>/dev/null; rsync -a -e "ssh $K -p $port" root@$ip:/app/run_a.log root@$ip:/app/run_b.log root@$ip:/app/precompute.log ../outputs/ 2>/dev/null
tail -n 2 ../outputs/run_a.log ../outputs/run_b.log; ls ../outputs*/*/metrics.json ../outputs*/*/*/arm.json 2>/dev/null
