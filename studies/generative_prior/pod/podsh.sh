#!/bin/bash
# usage: podsh.sh <name>  -> waits for ssh, writes <name>.ssh "ip port"; then: source <(podsh.sh <name> env) gives $S (ssh) and $R (rsync)
NAME=$1; cd "$(dirname "$0")"; ID=$(cat $NAME.id)
K="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -i $HOME/.runpod/ssh/runpodctl-ssh-key"
KEY=$(grep -i apikey ~/.runpod/config.toml | sed "s/.*= *//; s/[\"' ]//g")
if [ ! -s $NAME.ssh ]; then for i in $(seq 120); do
  ipport=$(curl -s -H "Content-Type: application/json" "https://api.runpod.io/graphql?api_key=$KEY" -d '{"query":"query { pod(input:{podId:\"'$ID'\"}) { runtime { ports { ip publicPort privatePort isIpPublic } } } }"}' |
           python3 -c "import json,sys; r=(json.load(sys.stdin)['data']['pod'] or {}).get('runtime') or {}; p=[q for q in r.get('ports') or [] if q['privatePort']==22 and q['isIpPublic']]; print(f\"{p[0]['ip']} {p[0]['publicPort']}\" if p else '')")
  [ -n "$ipport" ] && { echo "$ipport" > $NAME.ssh; break; }; timeout 20 tail -f /dev/null; done; fi
read ip port < $NAME.ssh
echo "S='ssh $K -p $port root@$ip'; R='rsync -a --partial -e \"ssh $K -p $port\"'; IP=$ip"
