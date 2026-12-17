#!/bin/bash
# Assemble a ready-to-run folder for another computer (SSD or network copy).
#   make_export.sh <data folder used on this machine> <export folder> [compose project] [env file]
# The image store's database is copied (stopped first, restarted after), so the other computer
# does not have to import anything. Library DICOM is left out: the database already holds it.
set -euo pipefail
SRC=${1:?data folder}; DST=${2:?export folder}; PROJ=${3:-ct-replay}; ENVF=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DST/data/library" "$DST/data/config" "$DST/images"
cp "$HERE/docker-compose.yml" "$DST/"; cp "$HERE/../README.md" "$HERE/../INSTALL_WINDOWS.md" "$DST/"
cat > "$DST/.env" <<'EOF'
# Edit the drive letter. Ports can be changed if taken.
CTR_DATA=D:/ctreplay/data
CTR_PORT=8080
ORTHANC_PORT=8042
DICOM_PORT=4242
EOF
rsync -a --delete --exclude dicom/ "$SRC/library/" "$DST/data/library/"
python3 - "$SRC/config/app.yaml" "$DST/data/config/app.yaml" <<'EOF'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])) if __import__("os").path.exists(sys.argv[1]) else {}
c["destinations"] = []; c["default_destination"] = None          # the lab sets its own PACS
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False)
EOF
# the library has no DICOM folders in the export, so there is nothing to import; keep an empty record
echo '{}' > "$DST/data/config/imported.json"
args=(-p "$PROJ" -f "$HERE/docker-compose.yml"); [ -n "$ENVF" ] && args=(--env-file "$ENVF" "${args[@]}")
docker compose "${args[@]}" stop orthanc
docker run --rm -v "$SRC/orthanc-db:/src:ro" -v "$DST/data:/dst" alpine sh -c 'rm -rf /dst/orthanc-db && cp -a /src /dst/orthanc-db && chmod -R a+rX /dst/orthanc-db'
docker compose "${args[@]}" start orthanc
docker save tivnanmatt/ct-replay:latest -o "$DST/images/ct-replay.tar"
docker save orthancteam/orthanc:25.1.1 -o "$DST/images/orthanc.tar"
du -sh "$DST"
