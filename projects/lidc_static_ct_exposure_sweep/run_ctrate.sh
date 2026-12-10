#!/bin/bash
# All six steps for one patient, inside the container:   bash run_ctrate.sh [valid_1001_a_1]        (about 4.5 minutes on one RTX 4090)
set -e; cd /demo; export CASE=${1:-${CASE:-valid_1001_a_1}}
for s in 1_preprocess.py 2_simulate_reconstruct.py 3_ctclip.py 4_monai_detector.py 5_nvreason.py 6_figure.py; do
  echo; echo "===== $s ====="; python $s
done
