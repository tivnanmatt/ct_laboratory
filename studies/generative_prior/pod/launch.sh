#!/bin/bash
# usage: launch.sh <name> [one_case|smoke]  (cfg_<tag>_a.yml on GPU 0: baselines + Flower; cfg_<tag>_b.yml on GPU 1: DPS)   after create_pod.sh: wait for ssh, copy inputs (CT-CLIP ckpt + 240-source Zernike model, 7.3 GB),
# run precompute (downloads the MAISI weights + CT-RATE labels on the pod) and start `ctlab pipeline run` in the background.
NAME=$1; TAG=${2:-one_case}; cd "$(dirname "$0")"; ID=$(cat $NAME.id)
K="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -i $HOME/.runpod/ssh/runpodctl-ssh-key"
KEY=$(grep -i apikey ~/.runpod/config.toml | sed "s/.*= *//; s/[\"' ]//g")
for i in $(seq 120); do      # GraphQL: the CLI table does not show ports
  ipport=$(curl -s -H "Content-Type: application/json" "https://api.runpod.io/graphql?api_key=$KEY" -d '{"query":"query { pod(input:{podId:\"'$ID'\"}) { runtime { ports { ip publicPort privatePort isIpPublic } } } }"}' |
           python3 -c "import json,sys; r=(json.load(sys.stdin)['data']['pod'] or {}).get('runtime') or {}; p=[q for q in r.get('ports') or [] if q['privatePort']==22 and q['isIpPublic']]; print(f\"{p[0]['ip']}:{p[0]['publicPort']}\" if p else '')")
  [ -n "$ipport" ] && break; echo "waiting for ssh ($i)"; timeout 20 tail -f /dev/null
done
ip=${ipport%%:*}; port=${ipport#*:}; echo "$ip $port" > $NAME.ssh; echo "ssh root@$ip -p $port"
S="ssh -n $K -p $port root@$ip"; R="rsync -a --partial -e \"ssh $K -p $port\""
until $S true 2>/dev/null; do timeout 10 tail -f /dev/null; done
eval $R /data/ctrate_pipeline/inputs_bundle/CT-CLIP_v2.pt /data/ctrate_pipeline/inputs_bundle/zernike_ring240_nx512 root@$ip:/app/inputs/
eval $R cfg_${TAG}_a.yml cfg_${TAG}_b.yml root@$ip:/app/configs/
$S "cd /app && (ctlab pipeline precompute configs/cfg_${TAG}_a.yml > precompute.log 2>&1 && ctlab pipeline precompute configs/cfg_${TAG}_b.yml >> precompute.log 2>&1 && \\
     (CUDA_VISIBLE_DEVICES=0 nohup ctlab pipeline run configs/cfg_${TAG}_a.yml > run_a.log 2>&1 &) && (CUDA_VISIBLE_DEVICES=1 nohup ctlab pipeline run configs/cfg_${TAG}_b.yml > run_b.log 2>&1 &)) > /dev/null 2>&1 &"
echo "started; follow with: ssh $K -p $port root@$ip tail -f /app/run_a.log /app/run_b.log"
