#!/bin/bash
# One LIDC patient, metrics only (inside the container):   bash run_lidc.sh [LIDC-IDRI-0596]
#   preprocessing (image + radiologist ground truth) -> static CT exposure sweep -> reconstruction -> CT-CLIP, MONAI detector, NV-Reason-CT -> metrics
# The reconstructed volumes are needed between the steps; they are kept in the output folder while it runs and deleted at the end.
# If a step fails they are kept, and running the same command again continues from the finished reconstructions.
# What stays: metrics.json, metrics_images.csv, metrics_nodules.csv, the per-model files (ctclip.csv, monai_detector.json, nvreason.csv, ...)
# and lidc_summary.png (one slice per exposure through the first ground-truth nodule).
set -e; cd /demo
export CASE=${1:-${CASE:-LIDC-IDRI-0596}} KEEP_IMAGES=0 REPORT_ARMS=${REPORT_ARMS:-none}
OUT=${WORK:-/work}/$CASE
# The MONAI detector was trained on most of LIDC (LUNA16).  Only its validation patients (lidc_validation_cases.txt) are a fair test.
if [ "$(python -c "import demo_common; print(demo_common.detector_split('$CASE'))")" = training ] && [ "${ALLOW_TRAINING_CASE:-0}" != 1 ]; then
  echo "$CASE is in the MONAI detector's training set: choose a patient from lidc_validation_cases.txt (or set ALLOW_TRAINING_CASE=1 to run it anyway)"; exit 1
fi
for s in 1_preprocess.py 2_simulate_reconstruct.py 3_ctclip.py 4_monai_detector.py 5_nvreason.py 7_lidc_metrics.py 8_lidc_figure.py; do
  echo; echo "===== $s ====="; python $s
done
rm -f "$OUT"/reference.npy "$OUT"/static_mAs*.npy; echo; echo "volumes deleted; metrics are in $OUT"
