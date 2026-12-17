# Installing the CT replay simulator on a Windows PC

Needs: Windows 10/11 with admin rights, 16 GB RAM or more, the SSD with the simulator data, a network
connection to Docker Hub (or the offline image file on the SSD).

## 1. Docker Desktop

1. Install Docker Desktop for Windows with the WSL 2 backend (default). Reboot if asked.
2. Docker Desktop → Settings → Resources: give it at least 8 GB memory.
3. Optional but recommended: Settings → Resources → Advanced → Disk image location: put it on the SSD,
   so the image store's database lives on the fast drive.
4. Check in PowerShell: `docker run --rm hello-world`

## 2. Files

The SSD holds a folder `ctreplay` with:

```
ctreplay\docker-compose.yml
ctreplay\.env               ports and paths (edit if a port is taken)
ctreplay\data\library\      patient packages (cards, thumbnails, slice stacks)
ctreplay\data\orthanc-db\   the image store, already filled with every DICOM series
ctreplay\data\config\       settings (PACS destinations are empty)
ctreplay\images\*.tar       offline copies of the two Docker images
```

`.env` for Windows:

```
CTR_DATA=D:/ctreplay/data
CTR_PORT=8080
ORTHANC_PORT=8042
DICOM_PORT=4242
```

(change `D:` to the SSD's drive letter)

## 3. Start

```powershell
cd D:\ctreplay
# offline only: docker load -i images\ct-replay.tar ; docker load -i images\orthanc.tar
docker compose up -d
```

Open http://localhost:8080. The image store arrives pre-filled, so there is no import step; the
status pill at the top should turn green within a minute.

## 4. Connect to the lab PACS

PACS & settings → Add destination: name, DICOM, the PACS's AE title, host and port → Save → Test.
On the PACS side, register this simulator as a modality: AE title `CTSIM`, this PC's IP address,
port 4242. Windows Firewall must allow inbound TCP 8080, 8042 and 4242 if other machines use them.

## 5. Kiosk

Chrome in kiosk mode: `chrome.exe --kiosk http://localhost:8080`, then press Kiosk in the app's top
bar. After two minutes without input it loops through the case studies.

## Update / stop

```powershell
docker compose pull ; docker compose up -d     # update the app
docker compose down                            # stop (data and settings are kept)
```
