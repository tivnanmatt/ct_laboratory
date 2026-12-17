# CT replay: a static CT scanner simulator

A kiosk and web app that behaves like a multi-source stationary CT scanner. It replays precomputed
virtual-CT studies at real scan speed, then sends the images to a PACS. It is meant for integration
labs that want a CT "device" on their network before the real scanner exists, the way patient
simulators stand in for monitors.

The app never simulates physics live. All reconstructions, doses and AI readings are computed in advance
by the virtual CT pipeline and packaged per patient. The browser draws the gantry, the sources firing,
the detector signal (a forward projection of the reconstructed slice, with photon noise for the chosen
exposure), the reconstruction filling in, the dose so far, and the AI reading at the end.

## Parts

| Part | What it does |
|---|---|
| `packager/build_case.py` | Turns one study patient into a library folder: `card.json`, thumbnail, slice stacks for the headline protocols, and every reconstruction as DICOM. Reads study paths from a private `sources.yaml`; patient data is never stored in this repository. |
| `app/` | FastAPI server and a single-page front end (no build step). Modes: patients gallery, patient viewer, scan replay, protocol comparison, send queue, PACS settings, kiosk idle loop. |
| `docker/` | `Dockerfile` for the app image (`tivnanmatt/ct-replay`), `docker-compose.yml` that pairs it with its own Orthanc (OHIF viewer, DICOMweb), and a test-only stand-in lab PACS. |

## How images move

The bundled Orthanc is the simulator's image store. On first start the app imports every DICOM series
in the library into it. Sending to a PACS is done by that Orthanc: DICOM C-STORE or DICOMweb STOW-RS,
configured on the settings page (stored in `config/app.yaml` on the data folder). Every simulated study
is labelled as simulated: patient ID `SIM-nnnn`, name `SIMULATED^SIM-nnnn`, manufacturer
"Static CT Simulator", and series descriptions that start with `SIM`.

Viewers: the patient page links to OHIF in the image store; 3D Slicer can connect to the image store's
DICOMweb endpoint (`http://<host>:8042/dicom-web`) and load any series side by side.

## Run

```bash
# data folder holds library/ (patient packages); config/ and orthanc-db/ are created next to it
export CTR_DATA=/path/to/ctreplay-data
docker compose -f docker/docker-compose.yml up -d
# open http://localhost:8080
```

Ports: `CTR_PORT` (app, 8080), `ORTHANC_PORT` (image store web, viewer, DICOMweb; 8042),
`DICOM_PORT` (image store DICOM, AE title `CTSIM`; 4242).

## Library format

```
library/SIM-nnnn/card.json               patient card: findings, report, dose per mAs, AI readings per protocol, series list
library/SIM-nnnn/thumb.webp
library/SIM-nnnn/stacks/<arm>/<lung|soft>/<k>.webp
library/SIM-nnnn/dicom/<series>/IMnnnn.dcm
```

An arm is a protocol `N<sources>_mAs<mAs per rotation>`; 14.61 mAs per rotation is 100 % exposure.
