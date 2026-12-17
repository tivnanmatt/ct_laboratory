"""CT replay app: serves the patient library, plays simulated scans, and sends DICOM through its own Orthanc.

Environment
    CTR_DATA      data folder (default /data): library/, config/ and Orthanc's storage live here
    ORTHANC_URL   the bundled Orthanc's REST API (default http://orthanc:8042)
    ORTHANC_PUBLIC  address the browser uses for the Orthanc viewer (default: same host, port 8042)
"""
import csv, io, json, os, threading, time, glob, logging
from typing import Optional
import httpx, yaml
from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

DATA = os.environ.get("CTR_DATA", "/data"); LIB = os.path.join(DATA, "library"); CFG_DIR = os.path.join(DATA, "config")
ORTHANC = os.environ.get("ORTHANC_URL", "http://orthanc:8042").rstrip("/")
os.makedirs(CFG_DIR, exist_ok=True)
CFG_PATH = os.path.join(CFG_DIR, "app.yaml"); LOG_PATH = os.path.join(CFG_DIR, "send_log.jsonl"); IMPORTED = os.path.join(CFG_DIR, "imported.json")
log = logging.getLogger("ctreplay"); logging.basicConfig(level=logging.INFO)
DEFAULT_CFG = {"destinations": [], "default_destination": None, "scan": {"rotation_s": 0.2, "table_step_s": 0.25, "speed": 1.0},
               "kiosk": {"attract_after_s": 120}, "calling_ae": "CTSIM"}
app = FastAPI(title="Static CT simulator")
lock = threading.Lock()
state = {"import": {"running": False, "done_series": 0, "total_series": 0, "error": None}}


# ---------------------------------------------------------------- config
def cfg():
    if not os.path.exists(CFG_PATH): yaml.safe_dump(DEFAULT_CFG, open(CFG_PATH, "w"), sort_keys=False)
    c = yaml.safe_load(open(CFG_PATH)) or {}
    for k, v in DEFAULT_CFG.items(): c.setdefault(k, v)
    return c


def save_cfg(c):
    tmp = CFG_PATH + ".tmp"; yaml.safe_dump(c, open(tmp, "w"), sort_keys=False); os.replace(tmp, CFG_PATH)


def orth(method, path, **kw):
    r = httpx.request(method, ORTHANC + path, timeout=kw.pop("timeout", 30), **kw)
    if r.status_code >= 400: raise HTTPException(502, f"Orthanc {method} {path}: {r.status_code} {r.text[:300]}")
    return r.json() if r.content and r.headers.get("content-type", "").startswith("application/json") else r.text


def push_destination_to_orthanc(d):
    """Mirror one destination into Orthanc, which does the actual DICOM networking."""
    if d["protocol"] == "dicom":
        orth("PUT", f"/modalities/{d['name']}", json={"AET": d["ae_title"], "Host": d["host"], "Port": int(d["port"]), "Manufacturer": "Generic"})
    else:
        body = {"Url": d["url"].rstrip("/") + "/"}
        if d.get("username"): body.update(Username=d["username"], Password=d.get("password", ""))
        orth("PUT", f"/dicom-web/servers/{d['name']}", json=body)


def sync_destinations():
    for d in cfg()["destinations"]:
        try: push_destination_to_orthanc(d)
        except Exception as e: log.warning("destination %s: %s", d["name"], e)


# ---------------------------------------------------------------- library
def cards():
    out = []
    for f in sorted(glob.glob(os.path.join(LIB, "*", "card.json"))):
        try: out.append(json.load(open(f)))
        except Exception as e: log.warning("bad card %s: %s", f, e)
    return out


def card(sid):
    f = os.path.join(LIB, sid, "card.json")
    if not os.path.exists(f): raise HTTPException(404, "unknown patient")
    c = json.load(open(f))
    c["movies"] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(LIB, sid, "movies", "*.mp4")))
    c["views"] = sorted(os.path.relpath(p, os.path.join(LIB, sid)) for p in glob.glob(os.path.join(LIB, sid, "views", "**", "*.webp"), recursive=True))
    return c


def summary(c):
    ref = c.get("ai", {}).get("reference", {})
    syb = ref.get("sybil") or c.get("ai", {}).get("N200_mAs14.61", {}).get("sybil")
    return {k: c.get(k) for k in ("sim_id", "title", "case_study", "tier", "age", "sex", "findings", "lung_cancer", "has_mc")} | \
           {"sybil6": syb[5] if syb else None, "n_arms": len(c.get("arms", [])), "n_series": len(c.get("series", [])),
            "movies": len(glob.glob(os.path.join(LIB, c["sim_id"], "movies", "*.mp4")))}


# ---------------------------------------------------------------- import library DICOM into the bundled Orthanc
def importer():
    st = state["import"]; st.update(running=True, error=None)
    try:
        done = json.load(open(IMPORTED)) if os.path.exists(IMPORTED) else {}
        todo = []
        for d in sorted(glob.glob(os.path.join(LIB, "*", "dicom", "*"))):
            if os.path.isdir(d) and done.get(d) != len(os.listdir(d)): todo.append(d)
        st.update(total_series=len(todo), done_series=0)
        from concurrent.futures import ThreadPoolExecutor
        cl = httpx.Client(timeout=120, limits=httpx.Limits(max_connections=16))
        def up(f):
            r = cl.post(ORTHANC + "/instances", content=open(f, "rb").read(), headers={"content-type": "application/dicom"})
            if r.status_code >= 400: raise RuntimeError(f"{f}: {r.status_code} {r.text[:200]}")
        with ThreadPoolExecutor(int(os.environ.get("CTR_IMPORT_THREADS", "8"))) as ex:
            for d in todo:
                files = sorted(glob.glob(os.path.join(d, "*.dcm")))
                list(ex.map(up, files))
                done[d] = len(files); st["done_series"] += 1
                json.dump(done, open(IMPORTED + ".tmp", "w")); os.replace(IMPORTED + ".tmp", IMPORTED)
    except Exception as e:
        st["error"] = str(e); log.exception("import failed")
    finally:
        st["running"] = False


def wait_orthanc_then_start():
    for _ in range(120):
        try: orth("GET", "/system"); break
        except Exception: time.sleep(2)
    sync_destinations(); importer()


@app.on_event("startup")
def _startup():
    threading.Thread(target=wait_orthanc_then_start, daemon=True).start()


# ---------------------------------------------------------------- API: library
@app.get("/api/status")
def status():
    try: s = orth("GET", "/system", timeout=3); ok = True
    except Exception as e: s = str(e); ok = False
    stats = {}
    if ok:
        try: stats = orth("GET", "/statistics", timeout=5)
        except Exception: pass
    return {"orthanc_public_port": int(os.environ.get("ORTHANC_PUBLIC_PORT", "8042")), "orthanc_ok": ok, "orthanc": s if ok else None, "orthanc_stats": stats, "import": state["import"], "patients": len(glob.glob(os.path.join(LIB, "*", "card.json")))}


@app.get("/api/patients")
def patients():
    return [summary(c) for c in cards()]


@app.get("/api/patients/{sid}")
def patient(sid: str):
    c = card(sid)
    c["orthanc_studies"] = {}; c["orthanc_series"] = {}
    try:
        uid2key = {v["uid"]: k for k, v in c.get("studies", {}).items()}
        for st in orth("POST", "/tools/find", json={"Level": "Study", "Query": {"PatientID": sid}, "Expand": True}):
            key = uid2key.get(st["MainDicomTags"]["StudyInstanceUID"], st["MainDicomTags"]["StudyInstanceUID"])
            c["orthanc_studies"][key] = st["ID"]
            for s in orth("GET", f"/studies/{st['ID']}/series"): c["orthanc_series"][s["MainDicomTags"].get("SeriesNumber")] = s["ID"]
    except Exception as e: log.warning("orthanc lookup %s: %s", sid, e)
    c["orthanc_study"] = c["orthanc_studies"].get("scan")
    return c


# ---------------------------------------------------------------- API: destinations
@app.get("/api/config")
def get_config():
    c = cfg(); c = json.loads(json.dumps(c))
    for d in c["destinations"]:
        if d.get("password"): d["password"] = "********"
    return c


@app.put("/api/config/scan")
def put_scan(body: dict = Body(...)):
    c = cfg(); c["scan"].update({k: float(v) for k, v in body.items() if k in ("rotation_s", "table_step_s", "speed")}); save_cfg(c); return c["scan"]


@app.post("/api/destinations")
def upsert_destination(d: dict = Body(...)):
    req = {"dicom": ("name", "ae_title", "host", "port"), "dicomweb": ("name", "url")}[d.get("protocol", "dicom")]
    for k in req:
        if not str(d.get(k, "")).strip(): raise HTTPException(400, f"missing {k}")
    d["name"] = "".join(ch for ch in d["name"] if ch.isalnum() or ch in "-_")
    c = cfg(); old = next((x for x in c["destinations"] if x["name"] == d["name"]), None)
    if old and d.get("password") == "********": d["password"] = old.get("password", "")
    c["destinations"] = [x for x in c["destinations"] if x["name"] != d["name"]] + [d]
    if not c.get("default_destination"): c["default_destination"] = d["name"]
    push_destination_to_orthanc(d); save_cfg(c); return d


@app.delete("/api/destinations/{name}")
def delete_destination(name: str):
    c = cfg(); d = next((x for x in c["destinations"] if x["name"] == name), None)
    if not d: raise HTTPException(404)
    c["destinations"] = [x for x in c["destinations"] if x["name"] != name]
    if c.get("default_destination") == name: c["default_destination"] = c["destinations"][0]["name"] if c["destinations"] else None
    try: orth("DELETE", f"/modalities/{name}" if d["protocol"] == "dicom" else f"/dicom-web/servers/{name}")
    except Exception: pass
    save_cfg(c); return {"ok": True}


@app.put("/api/destinations/{name}/default")
def set_default(name: str):
    c = cfg(); c["default_destination"] = name; save_cfg(c); return {"ok": True}


def dest(name):
    d = next((x for x in cfg()["destinations"] if x["name"] == name), None)
    if not d: raise HTTPException(404, "unknown destination")
    return d


@app.post("/api/destinations/{name}/test")
def test_destination(name: str):
    d = dest(name); t = time.time()
    try:
        if d["protocol"] == "dicom": orth("POST", f"/modalities/{name}/echo", json={"Timeout": 10}, timeout=20)
        else: orth("POST", f"/dicom-web/servers/{name}/get", json={"Uri": "/studies", "Arguments": {"limit": "1"}}, timeout=20)
        return {"ok": True, "ms": round(1000 * (time.time() - t))}
    except HTTPException as e:
        return {"ok": False, "error": e.detail}


# ---------------------------------------------------------------- API: send, jobs, verify, history
def series_ids(sid, which):
    c = patient(sid)
    if not c.get("orthanc_series"): raise HTTPException(409, "this patient's images are not in the local Orthanc yet (import still running?)")
    by_no = c["orthanc_series"]; keys = {s["key"]: s["number"] for s in c["series"]}
    if which == "all": nums = list(keys.values())
    elif which == "headline": nums = [keys[f"fbp_{a}"] for a in c["headline_arms"] if f"fbp_{a}" in keys] + ([keys["reference"]] if "reference" in keys else [])
    else: nums = [keys[k] for k in which.split(",") if k in keys]
    ids = [by_no[str(n)] for n in nums if str(n) in by_no]
    if not ids: raise HTTPException(400, "nothing to send")
    return ids


def record(entry):
    with lock, open(LOG_PATH, "a") as f: f.write(json.dumps(entry) + "\n")


@app.post("/api/send")
def send(body: dict = Body(...)):
    """body: {sim_id, series: 'headline' | 'all' | 'key1,key2', destination}"""
    name = body.get("destination") or cfg().get("default_destination")
    if not name: raise HTTPException(400, "no destination configured")
    d = dest(name); ids = series_ids(body["sim_id"], body.get("series", "headline"))
    if d["protocol"] == "dicom":
        r = orth("POST", f"/modalities/{name}/store", json={"Resources": ids, "Synchronous": False, "LocalAet": cfg().get("calling_ae", "CTSIM")})
    else:
        r = orth("POST", f"/dicom-web/servers/{name}/stow", json={"Resources": ids, "Synchronous": False})
    record({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sim_id": body["sim_id"], "series": body.get("series", "headline"), "n_series": len(ids), "destination": name, "job": r.get("ID"), "trigger": body.get("trigger", "manual")})
    return {"job": r.get("ID"), "n_series": len(ids)}


@app.get("/api/jobs")
def jobs():
    js = orth("GET", "/jobs?expand")
    hist = [json.loads(l) for l in open(LOG_PATH)] if os.path.exists(LOG_PATH) else []
    meta = {h.get("job"): h for h in hist}
    out = []
    for j in js:
        if j.get("Type") not in ("DicomModalityStore", "DicomWebStowClient", "OrthancPeerStore"): continue
        h = meta.get(j["ID"], {})
        out.append({"id": j["ID"], "state": j["State"], "progress": j.get("Progress"), "created": j.get("CreationTime"), "error": j.get("ErrorDescription") if j["State"] == "Failure" else None,
                    "detail": (j.get("ErrorDetails") or "")[:300], "sim_id": h.get("sim_id"), "destination": h.get("destination"), "series": h.get("series"), "n_series": h.get("n_series")})
    return sorted(out, key=lambda x: x["created"] or "", reverse=True)


@app.post("/api/jobs/{jid}/{action}")
def job_action(jid: str, action: str):
    if action not in ("cancel", "pause", "resume", "resubmit"): raise HTTPException(400)
    orth("POST", f"/jobs/{jid}/{action}", content=b""); return {"ok": True}


@app.post("/api/verify")
def verify(body: dict = Body(...)):
    """Ask the destination which series of this simulated patient it holds, with image counts."""
    name = body.get("destination") or cfg().get("default_destination"); d = dest(name); sid = body["sim_id"]
    if d["protocol"] == "dicom":
        q = orth("POST", f"/modalities/{name}/query", json={"Level": "Series", "Query": {"PatientID": sid, "SeriesNumber": "", "SeriesDescription": "", "NumberOfSeriesRelatedInstances": ""}}, timeout=60)
        ans = orth("GET", f"/queries/{q['ID']}/answers?expand&simplify")
        rows = [{"number": a.get("SeriesNumber"), "description": a.get("SeriesDescription"), "images": a.get("NumberOfSeriesRelatedInstances")} for a in ans]
    else:
        r = orth("POST", f"/dicom-web/servers/{name}/get", json={"Uri": "/series", "Arguments": {"PatientID": sid, "includefield": "00201209"}}, timeout=60)
        rows = [{"number": (x.get("00200011", {}).get("Value") or [None])[0], "description": (x.get("0008103E", {}).get("Value") or [None])[0], "images": (x.get("00201209", {}).get("Value") or [None])[0]} for x in (r if isinstance(r, list) else json.loads(r))]
    return {"destination": name, "series": sorted(rows, key=lambda r: int(r["number"] or 0))}


@app.get("/api/history")
def history():
    return [json.loads(l) for l in open(LOG_PATH)][::-1] if os.path.exists(LOG_PATH) else []


@app.get("/api/history.csv")
def history_csv():
    rows = history(); buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=["time", "sim_id", "series", "n_series", "destination", "job", "trigger"], extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    return PlainTextResponse(buf.getvalue(), media_type="text/csv", headers={"content-disposition": "attachment; filename=send_history.csv"})


@app.post("/api/import")
def reimport():
    if not state["import"]["running"]: threading.Thread(target=importer, daemon=True).start()
    return state["import"]


# ---------------------------------------------------------------- files
app.mount("/library", StaticFiles(directory=LIB, check_dir=False), name="library")
app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True), name="static")
