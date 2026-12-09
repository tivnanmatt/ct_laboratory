#!/bin/bash
# usage: prdit_setup.sh <name>   (after create_pod_gaming.sh <name>): code + TF-PRDiT + weights + truth volumes onto the pod
NAME=$1; cd "$(dirname "$0")"; rm -f $NAME.ssh; ./podsh.sh $NAME > $NAME.env; source $NAME.env
until timeout 20 $S true 2>/dev/null; do timeout 10 tail -f /dev/null; done
W=/data/temporal/ct_laboratory_generative; G=/data/ctrate_pipeline/generative/prdit
$S "mkdir -p /app/prdit /app/code /app/outputs/prdit"
eval $R --exclude .git --exclude pretrained $G/TF-PRDiT root@$IP:/app/prdit/
eval $R --exclude .git $W/studies root@$IP:/app/code/
eval $R $W/ct_laboratory/pipeline/static_ring.py root@$IP:/opt/ct_laboratory/ct_laboratory/pipeline/static_ring.py
eval $R $G/out/truth_2.5.pt root@$IP:/app/outputs/prdit/
$S "pip install -q timm gdown wandb h5py nibabel 2>&1 | grep -v WARN | tail -1; cd /app/prdit/TF-PRDiT && python -m gdown --folder https://drive.google.com/drive/folders/1nWWjnogMB_H6tNuBJfSwzeccak2RUIig -O pretrained 2>&1 | grep -v '%' | tail -1"
echo setup done
