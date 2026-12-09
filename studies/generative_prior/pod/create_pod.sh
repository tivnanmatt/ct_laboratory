#!/bin/bash
# usage: create_pod.sh <name> [gpu_count]  -> writes <name>.id; 2 GPUs (RTX PRO 6000 preferred, 5090 fallback), image tivnanmatt/ct-laboratory:generative, HF token passed at run time only.
# Uses the GraphQL CLI path (`runpodctl create pod`) because rest.runpod.io (new `pod create`) did not resolve on 2026-12-09.
NAME=$1; N=${2:-2}; IMG=tivnanmatt/ct-laboratory:generative; cd "$(dirname "$0")"
HF=$(cat /home/staticct/.cache/huggingface/token); PK=$(cat $HOME/.runpod/ssh/runpodctl-ssh-key.pub)
for attempt in $(seq 20); do
  for g in "NVIDIA RTX PRO 6000 Blackwell Server Edition" "NVIDIA RTX PRO 6000 Blackwell Workstation Edition" "NVIDIA H100 80GB HBM3" "NVIDIA GeForce RTX 5090"; do
    out=$(timeout 90 runpodctl create pod --name $NAME --secureCloud --gpuType "$g" --gpuCount $N --imageName $IMG --args "sleep infinity" \
          --env "HF_TOKEN=$HF" --env "PUBLIC_KEY=$PK" --containerDiskSize 150 --ports 22/tcp 2>&1)
    id=$(echo "$out" | grep -o 'pod "[a-z0-9]*"' | grep -o '[a-z0-9]\{8,\}'); [ -z "$id" ] && { echo "  no $N x $g: $(echo "$out" | tail -1 | head -c 120)" >&2; continue; }
    echo "got $N x $g: $id" >&2; echo $id > $NAME.id; echo $id; exit 0
  done; echo "round $attempt: nothing; wait 60 s" >&2; timeout 60 tail -f /dev/null
done; exit 1
