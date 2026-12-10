# LIDC static CT exposure sweep: at what exposure do AI models stop finding a lung nodule?

One LIDC-IDRI patient, end to end, in the `ct_laboratory` container:

1. read the chest CT and the radiologists' nodule outlines (the ground truth),
2. simulate a static CT scan of that patient at a list of exposures,
3. reconstruct each one,
4. ask three AI models about lung nodules on every image (CT-CLIP, the MONAI lung nodule detector, NV-Reason-CT),
5. score every image against the ground truth and save the metrics.

About 4.5 minutes per patient for six exposures on one RTX 4090. Only metrics and one summary picture are kept; the reconstructed
volumes are deleted at the end.

![Exposure sweep on LIDC-IDRI-0596](example_output/LIDC-IDRI-0596_ten_exposures/lidc_summary.png)

*LIDC-IDRI-0596, ten exposures from 16 down to 0.00006 mAs per rotation. Columns: the original rotating CT with the readers'
outlines, the same image without them, then static CT at each exposure. Top row: axial slice through the nodule; bottom row: 60 mm
zoom, with the MONAI detection at the nodule as a dashed box. Files: `example_output/`.*

## Example result (one patient, ramp FBP)

LIDC-IDRI-0596 has an 11.6 mm nodule outlined by all four readers and a 6.0 mm nodule outlined by three.

| Exposure (mAs per rotation) | Photons per pixel in air | RMSE (HU) | Detector score, 11.6 mm nodule | Detector score, 6.0 mm nodule | NV-Reason-CT P(nodule) | CT-CLIP P(nodule) |
|---|---|---|---|---|---|---|
| Original rotating CT | – | – | 1.00 | 0.99 | 1.00 | 0.53 |
| 16 | 240,000 | 64 | 0.99 | 0.99 | 1.00 | 0.61 |
| 4 | 60,000 | 65 | 0.99 | 0.99 | 1.00 | 0.62 |
| 1 | 15,000 | 68 | 0.99 | 0.99 | 1.00 | 0.60 |
| 0.25 | 3,750 | 84 | 0.99 | 0.98 | 1.00 | 0.58 |
| 0.0625 | 938 | 148 | 0.98 | 0.99 | 1.00 | 0.61 |
| 0.0156 | 234 | 228 | 0.99 | 0.94 | 1.00 | 0.64 |
| 0.0039 | 59 | 334 | 0.12 | 0.81 | 1.00 | 0.65 |
| 0.00098 | 15 | 427 | 0.00 | 0.00 | 0.99 | 0.51 |
| 0.00024 | 4 | 541 | 0.00 | 0.00 | 0.03 | 0.45 |
| 0.00006 | 1 | 584 | 0.00 | 0.00 | 0.00 | 0.46 |

- The detector keeps both nodules down to 0.0156 mAs per rotation, loses the larger one at 0.0039 and both at 0.00098.
  It fails where the contrast-to-noise ratio at the nodule falls to about 1.
- NV-Reason-CT answers "nodule present" two steps longer than the detector. Its answer is for the whole volume, so it cannot be tied to the nodule.
- CT-CLIP stays between 0.45 and 0.65 and does not separate the images.
- RMSE rises smoothly through the range in which detection drops from 0.99 to 0.12 in one step.

This is one patient with a fast reconstruction. It shows how the project works; it is not a result. See "Read this before trusting a number".

## Run it

On axis03 everything the container needs is already in place:

```bash
git clone https://github.com/tivnanmatt/ct_laboratory.git
cd ct_laboratory/projects/lidc_static_ct_exposure_sweep
nvidia-smi                                   # check that GPU 0 is free
bash run_container.sh                        # opens a shell inside the container, in /demo (= this folder)
bash run_lidc.sh                             # default patient LIDC-IDRI-0596      (or: bash run_lidc.sh LIDC-IDRI-0168)
exit
```

Results: `/data/tutorials/ctlab_vct_demo/work_<your user name>/<patient>/` (change with `WORK=...`). Finished runs to compare with
are in `example_output/`. One command without a shell: `bash run_container.sh bash run_lidc.sh LIDC-IDRI-0168`.

## The steps

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | `1_preprocess.py` | DICOM -> reference image on the 512 x 512 x n grid (0.75 x 0.75 x 1.5 mm); nodules and outlines moved to that grid (`ct_laboratory/pipeline/lidc.py`) | 15 s |
| 2 | `2_simulate_reconstruct.py` | static CT measurement at each exposure (`StaticCTPoisson`), reconstruction (`RampFBP`), RMSE / PSNR / SSIM | 30 s |
| 3 | `3_ctclip.py` | CT-CLIP: P(lung nodule) for the whole volume (zero-shot, 18 findings) | 45 s |
| 4 | `4_monai_detector.py` | MONAI lung nodule detector: boxes with scores (it says where) | 1 min |
| 5 | `5_nvreason.py` | NV-Reason-CT: P(lung nodule) from a yes / no question (18 s per image), optional written reports | 2.5 min |
| 7 | `7_lidc_metrics.py` | everything scored against the ground truth -> `metrics.json`, `metrics_images.csv`, `metrics_nodules.csv` | 5 s |
| 8 | `8_lidc_figure.py` | `lidc_summary.png` (the figure above) | 5 s |

Each step reads the files of the one before, so they can be run one at a time (`python 3_ctclip.py`). Steps 3, 4 and 5 are independent.
`run_lidc.sh` deletes the volumes only after every step succeeded; after a failure, the same command continues from what is there.
Step 6 (`6_figure.py`) belongs to `run_ctrate.sh`, the same sweep on a CT-RATE patient, which has only a report label and no outlines.

Settings shared by the steps are in `demo_common.py`. The reusable parts are in the package:

| | |
|---|---|
| `ct_laboratory.pipeline.lidc.LIDC` | LIDC-IDRI as an image dataset with ground truth nodules (readers merged, outlines, ratings) |
| `ct_laboratory.pipeline.simulators.StaticCTPoisson` | static CT measurement at a list of exposures |
| `ct_laboratory.pipeline.generative.RampFBP`, `ct_laboratory.pipeline.reconstructors.PLSPCG` | reconstruction: fast, or iterative |
| `ct_laboratory.pipeline.ctclip`, `ct_laboratory.pipeline.observers.monai_detector`, `ct_laboratory.pipeline.observers.nv_reason_ct` | the three AI models |

## Metrics (`metrics_nodules.csv`: one row per image and ground-truth nodule)

- `n_readers`: how many of the four radiologists outlined the nodule (4 = certain). `malignancy`, `subtlety`, `texture`: median rating, 1 to 5.
- `detector_score`: highest score of a MONAI box whose centre is inside the nodule; 0 = missed. `detected`: score >= 0.5.
- `contrast_hu`, `cnr`, `local_rmse_hu`: nodule against its surroundings, and the error near the nodule (definitions at the top of `7_lidc_metrics.py`).
- `metrics_images.csv`: per image RMSE, PSNR, SSIM, CT-CLIP and NV-Reason-CT P(lung nodule), detector sensitivity over nodules with >= 3 readers,
  false positives (boxes >= 0.5 on no ground-truth nodule).
- List patients and their nodules without reading images: `python -m ct_laboratory.pipeline.lidc 1 60` (first patient number, how many).

## Read this before trusting a number

- **The MONAI detector was trained on most of LIDC, so only its validation patients are a fair test.** LUNA16 is 888 of the LIDC-IDRI
  scans; the bundle's model used the split file `dataset_fold0.json`: 534 scans for training and 67 for validation (the 601 scans with a
  nodule marked by at least 3 readers). `lidc_monai_detector_split.csv` gives the set of every LIDC patient; `lidc_validation_cases.txt`
  lists the 63 validation patients that have annotation files. `run_lidc.sh` refuses a training patient, and the set is written
  into `metrics.json` and both CSV files. The model checkpoint was chosen on these 67 patients, so they are a validation set, not an
  untouched test set. NV-Reason-CT's training data may include LIDC as well; this has not been checked.
- **Ramp FBP is fast but its images are worse than iterative reconstruction.** It takes 1 s per exposure against about 5 minutes for
  `RECON=pls`. On a CT-RATE patient with a 4 mm nodule (`valid_1001_a_1`), RMSE at 16 mAs per rotation is 61 HU with FBP and 25 HU
  with `RECON=pls`; the detector keeps that nodule at 0.95 down to 1 mAs per rotation with `RECON=pls` and loses it at every exposure
  with FBP. Use FBP to learn the pipeline and to test code; use `RECON=pls` for anything about detectability.
- **The detector runs with a 384 x 384 x 160 sliding window** (the bundle's default is 512 x 512 x 192, which does not fit a 24 GB GPU
  in this image): scores differ by a few hundredths.
- **Below about 0.004 mAs per rotation the simulated measurement is photon starved** (counts are clipped before the logarithm), so the
  lowest exposures show the models failing on noise, not a realistic scan.
- **One patient shows how the project works.** Whether detection is preserved needs a cohort.
- **The simulation is simple**: mono-energetic beam, no scatter, 240 sources. Treat every number as a placeholder.

## Change things (environment variables, read by `demo_common.py`)

Set them inside the container, or in front of `run_container.sh` (it passes them in).

```bash
EXPOSURES=16,1,0.0625 bash run_lidc.sh              # another exposure list, mAs per rotation
EXPOSURES=16,4,1,0.25,0.0625,0.015625,0.00390625,0.0009765625,0.000244140625,0.00006103515625 bash run_lidc.sh
                                                    # down to where every model fails (the figure above, 6.6 minutes)
RECON=pls bash run_lidc.sh                          # iterative reconstruction (about 35 minutes per patient)
N_SOURCE=120 bash run_lidc.sh                       # source-count sweep with FBP (not yet tested at other source counts)
NODULE=2 python 8_lidc_figure.py                    # picture of the second ground-truth nodule (needs the volumes: run before they are deleted)
REPORT_ARMS=reference,static_mAs1 python 5_nvreason.py     # written reports for these images (about 10 s each)
```

`RECON=pls` has its fast preconditioner only for 240 sources. For many patients, loop `run_lidc.sh` over the IDs in
`lidc_validation_cases.txt` and concatenate the `metrics_*.csv` files. `sweep.yml` is the same sweep as a `ctlab pipeline run`
configuration (CT-RATE, iterative reconstruction, CT-CLIP as a metric); LIDC and the other two models are not in that pipeline yet.

## The container

`run_container.sh` is one `docker run` of the image `tivnanmatt/ct-laboratory:generative` (PyTorch, ct_laboratory with its compiled
CUDA projectors, the CT-CLIP code). It starts, you work, and it is removed when you exit; all state is in the mounted folders.
You run as yourself, so the files you write are yours. `ct_laboratory/pipeline/` of your clone is mounted over the copy in the image,
so the image does not need a rebuild for changes there.

| Inside the container | Variable | Default (axis03) | |
|---|---|---|---|
| `/demo` | – | this folder | the scripts |
| `/work` | `WORK` | `$CACHE/work_<user>` | your outputs |
| `/cache` | `CACHE` | `/data/tutorials/ctlab_vct_demo` | extra Python packages and the CT-CLIP text encoder, filled by `setup.sh` |
| `/data/LIDC` | `LIDC` | `/data/LIDC` | LIDC-IDRI as downloaded from TCIA (`LIDC-IDRI/<patient>/...`), read-only |
| `/data/ct-rate/hf` | `CTRATE` | `/data/ct-rate/hf` | CT-RATE, only for `run_ctrate.sh`, read-only |
| `/app/inputs` | `INPUTS` | `/data/ctrate_pipeline/inputs_bundle` | `CT-CLIP_v2.pt`; preconditioner for `RECON=pls`, read-only |
| `/models/monaidet` | `MONAIDET` | study cache | MONAI bundle `lung_nodule_ct_detection`, read-only |
| `/models/nvreason` | `NVREASON` | study cache | `nvidia/NV-Reason-CT`, read-only |

Also `GPU=1 bash run_container.sh`.

### Running on another machine

Needs Docker with the NVIDIA runtime and one GPU with 24 GB. Download LIDC-IDRI (TCIA), the CT-CLIP checkpoint `CT-CLIP_v2.pt`
(CT-RATE on Hugging Face, gated), the MONAI bundle (`MONAI/lung_nodule_ct_detection`) and `nvidia/NV-Reason-CT`; point the variables
above at them; then once: `HF_HUB_OFFLINE=0 CACHE=/somewhere bash run_container.sh bash setup.sh`.

## Data and models

- LIDC-IDRI: Armato SG III et al., The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI),
  Medical Physics 2011; data from The Cancer Imaging Archive, CC BY 3.0. The example pictures show slices of LIDC-IDRI-0596.
- `lidc_monai_detector_split.csv` is derived from the LUNA16 split files of the MONAI bundle (`LUNA16_datasplit`, fold 0).
- CT-CLIP (Hamamci et al.), MONAI model zoo `lung_nodule_ct_detection` (Apache-2.0), NV-Reason-CT (NVIDIA, OpenMDW-1.1): weights are
  not in this repository.
