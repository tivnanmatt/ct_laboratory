#!/bin/bash
# Start the ct_laboratory container for this project (from any folder of a clone of the repository).
#   bash run_container.sh                        interactive shell inside the container, in /demo (= this folder)
#   bash run_container.sh bash run_lidc.sh       run one command and exit
#   GPU=1 WORK=/data/somewhere EXPOSURES=16,1 bash run_container.sh bash run_lidc.sh LIDC-IDRI-0168
# The paths below are the ones on axis03; set the variables to run somewhere else (see README, "Running on another machine").
DEMO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$DEMO/../.." && pwd)
IMAGE=${IMAGE:-tivnanmatt/ct-laboratory:generative}                 # ct_laboratory + compiled CUDA projectors + CT-CLIP code
GPU=${GPU:-0}
CACHE=${CACHE:-/data/tutorials/ctlab_vct_demo}                      # shared: extra Python packages (deps/) and the CT-CLIP text encoder (hf_cache/), filled by setup.sh
WORK=${WORK:-$CACHE/work_$(id -un)}                                 # your outputs; one folder per user
LIDC=${LIDC:-/data/LIDC}                                            # LIDC-IDRI as downloaded from TCIA: $LIDC/LIDC-IDRI/<patient>/...
CTRATE=${CTRATE:-/data/ct-rate/hf}                                  # CT-RATE (only for run_ctrate.sh)
INPUTS=${INPUTS:-/data/ctrate_pipeline/inputs_bundle}               # CT-CLIP_v2.pt, and the preconditioner for RECON=pls
MODELS=${MODELS:-/data/home_offload_20261004/recon-dev_workspace/20261201_ctrate_staticct_sweep/cache}
MONAIDET=${MONAIDET:-$MODELS/monaidet/lung_nodule_ct_detection}     # MONAI bundle lung_nodule_ct_detection
NVREASON=${NVREASON:-$MODELS/nvreason/NV-Reason-CT}                 # nvidia/NV-Reason-CT
mkdir -p "$WORK/home" "$CACHE/deps" "$CACHE/hf_cache"
[ -t 0 ] && TTY=-it || TTY=-i
PASS=""; for v in CASE EXPOSURES RECON N_SOURCE KEEP_IMAGES REPORT_ARMS NODULE ALLOW_TRAINING_CASE MONAIDET_WINDOW; do [ -n "${!v+x}" ] && PASS="$PASS -e $v"; done
exec docker run --rm $TTY --gpus "device=$GPU" --shm-size 8g \
  -u "$(id -u):$(id -g)" -e USER="$(id -un)" -e HOME=/work/home $PASS \
  -e HF_HOME=/cache/hf_cache -e HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} -e CTLAB_OBSERVER_DEPS=/cache/deps -e MPLCONFIGDIR=/work/home/mpl -e PYTHONWARNINGS=ignore \
  -v "$DEMO":/demo -v "$WORK":/work -v "$CACHE":/cache \
  -v "$REPO/ct_laboratory/pipeline":/opt/ct_laboratory/ct_laboratory/pipeline:ro \
  -v "$CTRATE":/data/ct-rate/hf:ro -v "$LIDC":/data/LIDC:ro -v "$INPUTS":/app/inputs:ro \
  -v "$MONAIDET":/models/monaidet:ro -v "$NVREASON":/models/nvreason:ro \
  -w /demo --entrypoint "" "$IMAGE" "${@:-bash}"
