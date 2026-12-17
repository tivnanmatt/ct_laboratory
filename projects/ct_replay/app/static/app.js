"use strict";
/* Static CT simulator front end: gallery, patient viewer, live scan replay, comparison, PACS send. No build step. */
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const api = async (path, opt = {}) => {
  const r = await fetch(path, { headers: { "content-type": "application/json" }, ...opt, body: opt.body && typeof opt.body !== "string" ? JSON.stringify(opt.body) : opt.body });
  const t = await r.text(); let j; try { j = JSON.parse(t); } catch { j = t; }
  if (!r.ok) throw new Error((j && j.detail) || t || r.status); return j;
};
const toast = (msg, ms = 4000) => { const t = $("#toast"); t.innerHTML = msg; t.classList.remove("hidden"); clearTimeout(t._h); t._h = setTimeout(() => t.classList.add("hidden"), ms); };
const S = { patients: [], card: null, view: "gallery", win: "lung", arm: null, slice: 0, cfg: null, filter: "all", kiosk: false, attract: false };
const FULL_MAS = 14.61, RING_SRC_R = 500, RING_MOD_R = 400, N_POS = 400, N_MOD = 72, MOD_PER_SRC = 30;
let ORTHANC_PUBLIC = `${location.protocol}//${location.hostname}:8042`;
const armLabel = a => { const m = /N(\d+)_mAs([\d.]+)/.exec(a); if (!m) return a; const n = +m[1], mas = +m[2]; return `${n} sources · ${mas === 0 ? "noise-free" : (+(100 * mas / FULL_MAS).toPrecision(3)) + "% exposure"}`; };
const armParse = a => { const m = /N(\d+)_mAs([\d.]+)/.exec(a); return { n: +m[1], mas: +m[2] }; };
const ohifUrl = (c, key = "scan") => c.orthanc_studies?.[key] ? `${ORTHANC_PUBLIC}/ohif/viewer?url=../studies/${c.orthanc_studies[key]}/ohif-dicom-json` : "#";
const stackUrl = (sid, arm, win, k) => `/library/${sid}/stacks/${arm}/${win}/${String(k).padStart(3, "0")}.webp`;

/* ------------------------------------------------------------------ navigation */
function show(view) {
  S.view = view; $$("main > section").forEach(s => s.classList.toggle("hidden", s.id !== "v-" + view));
  $$("#nav button").forEach(b => b.classList.toggle("on", b.dataset.view === view || (view === "patient" && b.dataset.view === "gallery")));
  if (view === "send") refreshSend(); if (view === "settings") refreshSettings(); if (view === "compare") renderCompare(); if (view === "scan") prepScanView();
  window.scrollTo(0, 0);
}
$$("#nav button").forEach(b => b.onclick = () => show(b.dataset.view));
$$("[data-go]").forEach(b => b.onclick = () => show(b.dataset.go));

/* ------------------------------------------------------------------ status bar */
async function refreshStatus() {
  try {
    const s = await api("/api/status"); const o = $("#st-orthanc");
    const imp = s.import; let txt = "Image store";
    if (imp.running) txt = `Importing images ${imp.done_series}/${imp.total_series}`; else if (imp.error) txt = "Image import error";
    o.innerHTML = `<span class="dot ${s.orthanc_ok ? (imp.running ? "warn" : imp.error ? "bad" : "ok") : "bad"}"></span>${txt}`;
    o.title = imp.error || "";
    S.status = s; ORTHANC_PUBLIC = `${location.protocol}//${location.hostname}:${s.orthanc_public_port || 8042}`;
  } catch { $("#st-orthanc").innerHTML = `<span class="dot bad"></span>Server offline`; }
  try {
    S.cfg = await api("/api/config"); const d = S.cfg.default_destination;
    $("#st-dest").innerHTML = d ? `<span class="dot ok"></span>PACS: ${d}` : `<span class="dot"></span>No PACS set`;
  } catch {}
}
setInterval(refreshStatus, 5000);

/* ------------------------------------------------------------------ gallery */
async function loadPatients() {
  S.patients = await api("/api/patients");
  const fs = new Set(); S.patients.forEach(p => (p.findings || []).forEach(f => fs.add(f)));
  $("#g-finding").innerHTML = `<option value="">Any finding</option>` + [...fs].sort().map(f => `<option>${f}</option>`).join("");
  const nCase = S.patients.filter(p => p.case_study).length, nFull = S.patients.filter(p => p.tier === "full").length;
  $("#g-sub").textContent = `${S.patients.length} simulated patients · ${nCase} case studies · ${nFull} with the full simulation chain (Monte Carlo scatter, dose, every protocol and reconstruction method)`;
  renderGallery();
}
function renderGallery() {
  const q = $("#g-search").value.toLowerCase(), fnd = $("#g-finding").value;
  let ps = S.patients.filter(p => S.filter === "all" || (S.filter === "case" && p.case_study) || (S.filter === "full" && p.tier === "full") || (S.filter === "lc" && p.lung_cancer));
  if (fnd) ps = ps.filter(p => (p.findings || []).includes(fnd));
  if (q) ps = ps.filter(p => (p.sim_id + " " + p.title + " " + (p.findings || []).join(" ")).toLowerCase().includes(q));
  ps.sort((a, b) => (b.case_study - a.case_study) || ((b.tier === "full") - (a.tier === "full")) || a.sim_id.localeCompare(b.sim_id));
  $("#g-grid").innerHTML = ps.map(p => `
    <div class="card" data-sid="${p.sim_id}">
      ${p.case_study ? `<div class="badge-corner">CASE STUDY</div>` : ""}
      <div class="img" style="background-image:url('/library/${p.sim_id}/thumb.webp')"></div>
      <div class="body">
        <div class="id"><span>${p.sim_id}</span><span>${p.sex || ""} ${p.age ? (+p.age.replace("Y", "")) + " y" : ""}</span></div>
        <div class="title">${p.title}</div>
        <div class="tags">
          ${p.tier === "full" ? `<span class="tag full">Full chain</span>` : `<span class="tag">Images only</span>`}
          ${p.lung_cancer ? `<span class="tag risk">Lung cancer</span>` : ""}
          ${p.sybil6 != null ? `<span class="tag">6-yr risk ${(100 * p.sybil6).toFixed(0)}%</span>` : ""}
          ${(p.findings || []).slice(0, 3).map(f => `<span class="tag">${f}</span>`).join("")}
          ${(p.findings || []).length > 3 ? `<span class="tag">+${p.findings.length - 3}</span>` : ""}
        </div>
      </div>
    </div>`).join("") || `<div class="sub">No patients match.</div>`;
  $$("#g-grid .card").forEach(c => c.onclick = () => openPatient(c.dataset.sid));
}
$$("#g-filters .chip").forEach(c => c.onclick = () => { S.filter = c.dataset.f; $$("#g-filters .chip").forEach(x => x.classList.toggle("on", x === c)); renderGallery(); });
$("#g-finding").onchange = renderGallery; $("#g-search").oninput = renderGallery;

/* ------------------------------------------------------------------ patient */
const imgCache = new Map();
function preload(url) { if (!imgCache.has(url)) { const i = new Image(); i.decoding = "async"; i.src = url; imgCache.set(url, i); } return imgCache.get(url); }
async function openPatient(sid, go = true) {
  const c = await api(`/api/patients/${sid}`); S.card = c;
  S.arm = c.stack_arms.includes("N200_mAs14.61") ? "N200_mAs14.61" : c.stack_arms[0];
  S.slice = c.lesion ? c.lesion.ijk[2] : c.thumb_slice;
  $("#p-title").textContent = `${c.sim_id} · ${c.title}`;
  $("#p-sub").textContent = c.tier === "full" ? `Full simulation chain: ${c.arms.length} protocols × 4 reconstruction methods, Monte Carlo scatter, organ dose` : `Reconstructions of ${c.arms.length} protocols`;
  $("#p-arm").innerHTML = c.stack_arms.map(a => `<option value="${a}">${armLabel(a)}</option>`).join(""); $("#p-arm").value = S.arm;
  const nz = c.grid.shape[2]; $("#p-slice").max = nz - 1; $("#p-slice").value = S.slice;
  const d = c.dose, full = d ? (x => x * FULL_MAS) : null;
  $("#p-kv").innerHTML = [
    ["Simulated ID", c.sim_id], ["Age / sex", `${c.age ? +c.age.replace("Y", "") : "–"} / ${c.sex || "–"}`],
    ["Findings (labels)", (c.findings || []).join(", ") || "none"],
    ["Lung cancer", c.lung_cancer ? "yes" : "no"],
    ["Original scanner", c.original_scanner?.model ? `${c.original_scanner.manufacturer} ${c.original_scanner.model}, CTDIvol ${c.original_scanner.ctdivol_mGy?.toFixed(1)} mGy` : "–"],
    ["Simulated dose at 100%", d ? `CTDIvol ${full(d.ctdivol_mGy).toFixed(1)} mGy · DLP ${full(d.dlp_mGycm).toFixed(0)} mGy·cm · E ${full(d.effective_mSv).toFixed(1)} mSv` : "not simulated"],
    ["Scan length", d ? `${d.scan_length_cm} cm · ${d.n_rotations} rotations` : "–"],
    ["Image series", `${c.series.length} in the image store`],
  ].map(([k, v]) => `<div>${k}</div><div>${v}</div>`).join("");
  $("#p-report").innerHTML = `<p><b>Findings.</b> ${c.report.findings || "–"}</p><p><b>Impression.</b> ${c.report.impression || "–"}</p>`;
  $("#p-ohif").href = ohifUrl(c);
  $("#p-ohif").style.opacity = c.orthanc_study ? 1 : .4;
  renderPatientAI(); drawPatientSlice(); preloadStack(sid, S.arm, S.win);
  if (go) show("patient");
}
function preloadStack(sid, arm, win) { const nz = S.card.grid.shape[2]; for (let k = 0; k < nz; k++) preload(stackUrl(sid, arm, win, k)); }
function drawPatientSlice() {
  const c = S.card; if (!c) return;
  $("#p-img").src = stackUrl(c.sim_id, S.arm, S.win, S.slice);
  const zmm = (S.slice * c.grid.dz).toFixed(1);
  $("#p-ov").innerHTML = `${c.sim_id}<br>${armLabel(S.arm)}<br>analytic reconstruction`;
  $("#p-ovr").innerHTML = `slice ${S.slice + 1}/${c.grid.shape[2]}<br>z ${zmm} mm<br>${S.win === "lung" ? "W 1500 L −600" : "W 400 L 40"}`;
}
function meanProbs(ai) {
  const obs = Object.entries(ai || {}).filter(([k, v]) => typeof v === "object" && !Array.isArray(v) && k !== "nodule_detector");
  const acc = {}; obs.forEach(([, p]) => Object.entries(p).forEach(([f, x]) => (acc[f] = acc[f] || []).push(x)));
  return Object.entries(acc).map(([f, xs]) => [f, xs.reduce((a, b) => a + b, 0) / xs.length, xs.length]).sort((a, b) => b[1] - a[1]);
}
function aiBars(el, ai, positives, animate = true) {
  const rows = meanProbs(ai).slice(0, 8), syb = ai?.sybil, det = ai?.nodule_detector;
  el.innerHTML = rows.map(([f, p]) => `<div class="row"><span>${f}${positives.includes(f) ? " ●" : ""}</span><div class="track"><div class="fill ${positives.includes(f) ? "pos" : ""}" data-w="${(100 * p).toFixed(1)}"></div></div><span>${(100 * p).toFixed(0)}%</span></div>`).join("")
    + (syb ? `<div class="row"><span><b>Lung cancer risk, 6 years</b></span><div class="track"><div class="fill pos" data-w="${(100 * syb[5]).toFixed(1)}"></div></div><span>${(100 * syb[5]).toFixed(0)}%</span></div>` : "")
    + (det ? `<div class="row"><span>Nodule detector</span><div class="track"><div class="fill" data-w="${(100 * det.p).toFixed(1)}"></div></div><span>${(100 * det.p).toFixed(0)}%</span></div>` : "");
  const go = () => $$(".fill", el).forEach(f => f.style.width = f.dataset.w + "%");
  animate ? requestAnimationFrame(() => setTimeout(go, 30)) : go();
}
function renderPatientAI() {
  const c = S.card, ai = c.ai[S.arm] || c.ai["reference"];
  $("#p-ai-sub").textContent = `${c.ai[S.arm] ? armLabel(S.arm) : "original scan"} · mean of ${meanProbs(ai)[0]?.[2] || 0} classifiers · ● = finding in the label set`;
  aiBars($("#p-ai"), ai, c.findings || []);
}
$$("#p-win button").forEach(b => b.onclick = () => { S.win = b.dataset.w; $$("#p-win button").forEach(x => x.classList.toggle("on", x === b)); drawPatientSlice(); preloadStack(S.card.sim_id, S.arm, S.win); });
$("#p-arm").onchange = e => { S.arm = e.target.value; drawPatientSlice(); renderPatientAI(); preloadStack(S.card.sim_id, S.arm, S.win); };
$("#p-slice").oninput = e => { S.slice = +e.target.value; drawPatientSlice(); };
$("#p-viewer").addEventListener("wheel", e => { e.preventDefault(); const nz = S.card.grid.shape[2]; S.slice = Math.max(0, Math.min(nz - 1, S.slice + (e.deltaY > 0 ? -1 : 1))); $("#p-slice").value = S.slice; drawPatientSlice(); }, { passive: false });
$("#p-scan").onclick = () => show("scan");
$("#p-compare").onclick = () => show("compare");
$("#p-send").onclick = () => sendDialog(S.card);

/* ------------------------------------------------------------------ send dialog */
function sendDialog(c, armDefault) {
  const dests = (S.cfg?.destinations || []);
  if (!dests.length) { toast("No PACS destination yet. Add one under PACS &amp; settings."); show("settings"); return; }
  const arm = armDefault || S.arm;
  const m = document.createElement("div"); m.className = "attract"; m.style.background = "rgba(0,0,0,.7)"; m.style.cursor = "default";
  m.innerHTML = `<div class="panel" style="min-width:520px"><h2>Send ${c.sim_id} to PACS</h2>
    <div class="form"><label>What</label><select id="sd-what">
      <option value="fbp_${arm}">This protocol: ${armLabel(arm)}</option>
      <option value="headline">Headline protocols + original (${c.headline_arms.length + 1} series)</option>
      <option value="all">Everything (${c.series.length} series)</option></select>
    <label>Destination</label><select id="sd-dest">${dests.map(d => `<option ${d.name === S.cfg.default_destination ? "selected" : ""}>${d.name}</option>`).join("")}</select>
    <span></span><div style="display:flex;gap:8px"><button class="btn primary" id="sd-go">Send</button><button class="btn" id="sd-x">Cancel</button></div></div></div>`;
  document.body.appendChild(m);
  $("#sd-x", m).onclick = () => m.remove();
  $("#sd-go", m).onclick = async () => {
    try { const r = await api("/api/send", { method: "POST", body: { sim_id: c.sim_id, series: $("#sd-what", m).value, destination: $("#sd-dest", m).value } }); toast(`Sending ${r.n_series} series. Progress under Send queue.`); }
    catch (e) { toast("Send failed: " + e.message, 8000); }
    m.remove();
  };
}

/* ------------------------------------------------------------------ compare */
function renderCompare() {
  const c = S.card; if (!c) { $("#c-grid").innerHTML = `<div class="sub">Choose a patient first.</div>`; return; }
  $("#c-sub").textContent = `${c.sim_id} · analytic reconstruction of each protocol · same slice`;
  $("#c-slice").max = c.grid.shape[2] - 1; $("#c-slice").value = S.slice;
  $("#c-ohif").href = ohifUrl(c, "methods"); $("#c-ohif2").href = ohifUrl(c, "sweep");
  const order = [...c.stack_arms].sort((a, b) => armParse(b).n - armParse(a).n || armParse(b).mas - armParse(a).mas);
  $("#c-grid").innerHTML = order.map(a => `<div class="cell viewer"><img data-arm="${a}"><div class="cap">${armLabel(a)}</div></div>`).join("");
  drawCompare(); c.stack_arms.forEach(a => preloadStack(c.sim_id, a, S.win));
}
function drawCompare() { $$("#c-grid img").forEach(i => i.src = stackUrl(S.card.sim_id, i.dataset.arm, S.win, S.slice)); }
$("#c-slice").oninput = e => { S.slice = +e.target.value; drawCompare(); };
$$("#c-win button").forEach(b => b.onclick = () => { S.win = b.dataset.w; $$("#c-win button").forEach(x => x.classList.toggle("on", x === b)); drawCompare(); });
$("#c-grid").addEventListener("wheel", e => { if (!S.card) return; e.preventDefault(); S.slice = Math.max(0, Math.min(S.card.grid.shape[2] - 1, S.slice + (e.deltaY > 0 ? -1 : 1))); $("#c-slice").value = S.slice; drawCompare(); }, { passive: false });

/* ------------------------------------------------------------------ scan replay */
const SC = { running: false, raf: 0 };
function prepScanView() {
  const c = S.card;
  if (!c) { $("#s-title").textContent = "Scan"; $("#s-sub").textContent = "Choose a patient on the Patients page"; return; }
  $("#s-title").textContent = `Scan ${c.sim_id}`; $("#s-sub").textContent = c.title;
  const arms = c.stack_arms.map(armParse), ns = [...new Set(arms.map(a => a.n))].sort((a, b) => b - a);
  const cur = armParse(S.arm || c.stack_arms[0]);
  $("#s-n").innerHTML = ns.map(n => `<option value="${n}" ${n === cur.n ? "selected" : ""}>${n} sources</option>`).join("");
  const fillMas = () => { const n = +$("#s-n").value; const ms = arms.filter(a => a.n === n).map(a => a.mas).sort((a, b) => b - a);
    $("#s-mas").innerHTML = ms.map(m => `<option value="${m}">${m === 0 ? "noise-free" : (+(100 * m / FULL_MAS).toPrecision(3)) + "% (" + m + " mAs/rot)"}</option>`).join(""); };
  $("#s-n").onchange = fillMas; fillMas();
  if (!SC.running) idleScanCanvases();
}
function idleScanCanvases() {
  const c = S.card; drawRing({ fired: -1, rot: 0, n: +$("#s-n").value || 200, beam: false });
  ["c-sino", "c-prof", "c-ax", "c-cor"].forEach(id => { const cv = $("#" + id), g = cv.getContext("2d"); g.fillStyle = "#000"; g.fillRect(0, 0, cv.width, cv.height); });
  $("#s-ai").innerHTML = ""; setPhase("Ready", "", "", "");
}
function setPhase(a, b, c, d) { [a, b, c, d].forEach((t, i) => { const e = $("#s-phase" + (i + 1)); e.textContent = t; e.classList.toggle("live", /firing|acquiring|reconstructing|reading/i.test(t)); }); }

/* load the stack of one arm and derive: attenuation map for the live projection, coronal reformat */
async function loadScanStack(c, arm) {
  const nz = c.grid.shape[2], [W, H] = [c.grid.stack_size, Math.round(c.grid.stack_size * c.grid.shape[1] / c.grid.shape[0])];
  const imgs = await Promise.all([...Array(nz).keys()].map(k => new Promise(res => { const i = preload(stackUrl(c.sim_id, arm, "lung", k)); if (i.complete && i.naturalWidth) res(i); else { i.onload = () => res(i); i.onerror = () => res(null); } })));
  const off = document.createElement("canvas"); off.width = W; off.height = H; const g = off.getContext("2d", { willReadFrequently: true });
  const yRow = c.lesion ? Math.round(c.lesion.ijk[1] * H / c.grid.shape[1]) : Math.round(H * 0.45);
  const cor = new ImageData(W, nz);
  const MW = 128, MH = Math.round(MW * H / W), mu = [];                      // attenuation maps (1/mm), 3 mm pixels
  const small = document.createElement("canvas"); small.width = MW; small.height = MH; const gs = small.getContext("2d", { willReadFrequently: true });
  imgs.forEach((im, k) => {
    if (!im) { mu.push(new Float32Array(MW * MH)); return; }
    g.drawImage(im, 0, 0, W, H); const row = g.getImageData(0, yRow, W, 1).data; cor.data.set(row, (nz - 1 - k) * W * 4);
    gs.drawImage(im, 0, 0, MW, MH); const d = gs.getImageData(0, 0, MW, MH).data, m = new Float32Array(MW * MH);
    for (let i = 0; i < MW * MH; i++) { const hu = d[4 * i] / 255 * 1500 - 1350; m[i] = Math.max(0, 0.0195 * (1 + hu / 1000)); }
    mu.push(m);
  });
  return { imgs, cor, mu, MW, MH, W, H, yRow, pix: c.grid.dx * c.grid.shape[0] / MW };
}

/* fan geometry: each source lights the 30 modules opposite it; 8 rays per module for the display */
const RAYS_PER_MOD = 8, NBINS = MOD_PER_SRC * RAYS_PER_MOD;
function project(mu, MW, MH, pix, theta) {
  const sx = RING_SRC_R * Math.cos(theta), sy = RING_SRC_R * Math.sin(theta), out = new Float32Array(NBINS);
  const m0 = Math.round((theta + Math.PI) / (2 * Math.PI / N_MOD)) - MOD_PER_SRC / 2, half = MW * pix / 2, halfy = MH * pix / 2;
  for (let b = 0; b < NBINS; b++) {
    const mod = m0 + Math.floor(b / RAYS_PER_MOD), u = (b % RAYS_PER_MOD + 0.5) / RAYS_PER_MOD - 0.5;
    const phi = mod * 2 * Math.PI / N_MOD + u * (32 / RING_MOD_R);
    const dx = RING_MOD_R * Math.cos(phi) - sx, dy = RING_MOD_R * Math.sin(phi) - sy, L = Math.hypot(dx, dy);
    // clip to the reconstruction box
    let t0 = 0, t1 = 1;
    for (const [p, d, lo, hi] of [[sx, dx, -half, half], [sy, dy, -halfy, halfy]]) {
      if (Math.abs(d) < 1e-9) { if (p < lo || p > hi) { t0 = 1; t1 = 0; } continue; }
      let a = (lo - p) / d, c = (hi - p) / d; if (a > c) [a, c] = [c, a]; t0 = Math.max(t0, a); t1 = Math.min(t1, c);
    }
    if (t1 <= t0) { out[b] = 0; continue; }
    const ns = 96, dt = (t1 - t0) / ns, step = dt * L; let s = 0;
    for (let i = 0; i < ns; i++) {
      const t = t0 + (i + 0.5) * dt, x = (sx + t * dx + half) / pix - 0.5, y = (-(sy + t * dy) + halfy) / pix - 0.5;   // y up in the ring frame, rows down in the image
      const xi = x | 0, yi = y | 0; if (xi < 0 || yi < 0 || xi >= MW - 1 || yi >= MH - 1) continue;
      const fx = x - xi, fy = y - yi, k = yi * MW + xi;
      s += (mu[k] * (1 - fx) + mu[k + 1] * fx) * (1 - fy) + (mu[k + MW] * (1 - fx) + mu[k + MW + 1] * fx) * fy;
    }
    out[b] = s * step;
  }
  return out;
}
const gauss = () => { let u = 0, v = 0; while (!u) u = Math.random(); v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };

function drawRing(st) {
  const cv = $("#c-ring"), g = cv.getContext("2d"), W = cv.width, cx = W / 2, cy = W / 2, sc = (W / 2 - 30) / RING_SRC_R;
  g.fillStyle = "#000"; g.fillRect(0, 0, W, W);
  const grd = g.createRadialGradient(cx, cy, 10, cx, cy, W / 2); grd.addColorStop(0, "#0b1320"); grd.addColorStop(1, "#000"); g.fillStyle = grd; g.fillRect(0, 0, W, W);
  // patient slice in the bore (mm scale)
  if (st.img) { const w = st.mmW * sc, h = st.mmH * sc; g.globalAlpha = 0.95; g.drawImage(st.img, cx - w / 2, cy - h / 2, w, h); g.globalAlpha = 1; }
  // beam fan
  if (st.beam && st.theta != null) {
    const sx = cx + RING_SRC_R * sc * Math.cos(st.theta), sy = cy - RING_SRC_R * sc * Math.sin(st.theta);
    const a0 = st.theta + Math.PI - (MOD_PER_SRC / 2) * 2 * Math.PI / N_MOD, a1 = st.theta + Math.PI + (MOD_PER_SRC / 2) * 2 * Math.PI / N_MOD;
    const fan = g.createRadialGradient(sx, sy, 5, sx, sy, 900 * sc); fan.addColorStop(0, "rgba(255,211,107,.55)"); fan.addColorStop(1, "rgba(255,170,60,.05)");
    g.fillStyle = fan; g.beginPath(); g.moveTo(sx, sy);
    for (let a = a0; a <= a1 + 1e-6; a += (a1 - a0) / 40) g.lineTo(cx + RING_MOD_R * sc * Math.cos(a), cy - RING_MOD_R * sc * Math.sin(a));
    g.closePath(); g.fill();
  }
  // detector modules
  for (let m = 0; m < N_MOD; m++) {
    const a = m * 2 * Math.PI / N_MOD; let lit = false;
    if (st.beam && st.theta != null) { let d = ((a - (st.theta + Math.PI)) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI; lit = Math.abs(d) <= (MOD_PER_SRC / 2) * 2 * Math.PI / N_MOD; }
    g.strokeStyle = lit ? "#7fd4ff" : "#2a3646"; g.lineWidth = lit ? 9 : 7; g.beginPath();
    g.arc(cx, cy, RING_MOD_R * sc, -(a + 0.039), -(a - 0.039), false); g.stroke();
  }
  // sources
  const step = N_POS / st.n;
  for (let p = 0; p < N_POS; p++) {
    const a = p * 2 * Math.PI / N_POS, x = cx + RING_SRC_R * sc * Math.cos(a), y = cy - RING_SRC_R * sc * Math.sin(a);
    const used = Math.abs(p / step - Math.round(p / step)) < 1e-6;
    g.fillStyle = used ? "#3a5670" : "#1a222d"; g.beginPath(); g.arc(x, y, used ? 3.2 : 2, 0, 7); g.fill();
  }
  if (st.recent) st.recent.forEach(([a, age]) => {
    const x = cx + RING_SRC_R * sc * Math.cos(a), y = cy - RING_SRC_R * sc * Math.sin(a);
    g.fillStyle = `rgba(255,211,107,${Math.max(0, 1 - age)})`; g.shadowColor = "#ffd36b"; g.shadowBlur = 18 * (1 - age); g.beginPath(); g.arc(x, y, 6 * (1 - age) + 3, 0, 7); g.fill(); g.shadowBlur = 0;
  });
  g.fillStyle = "#8a97a8"; g.font = "600 22px Inter, Segoe UI, sans-serif"; g.textAlign = "left";
  g.fillText(`${st.n} sources · 72 detector modules`, 24, 40);
  if (st.rot) { g.textAlign = "right"; g.fillText(`rotation ${st.rot}`, W - 24, 40); }
  if (st.tableMoving) { g.textAlign = "center"; g.fillStyle = "#3fb6ff"; g.fillText("table stepping 9 mm", cx, W - 26); }
}

async function startScan(opts = {}) {
  const c = S.card; if (!c || SC.running) return;
  const n = +$("#s-n").value, mas = +$("#s-mas").value, arm = `N${n}_mAs${mas}`;
  if (!c.stack_arms.includes(arm)) { toast("This protocol has no replay images."); return; }
  S.arm = arm; SC.running = true; SC.stop = false; $("#s-go").disabled = true;
  setPhase("Loading", "", "", ""); $("#s-ai").innerHTML = "";
  const D = await loadScanStack(c, arm); SC.D = D; if (SC.stop) return endScan();
  const cfg = S.cfg?.scan || { rotation_s: 0.2, table_step_s: 0.25 }, speed = +$("#s-speed").value * (opts.speed || 1);
  const nz = c.grid.shape[2], nRot = c.dose?.n_rotations || Math.ceil((nz - 1) / 6) + 1, rotS = cfg.rotation_s, stepS = cfg.table_step_s, total = nRot * (rotS + stepS);
  const I0 = mas > 0 ? 262980 * (mas / FULL_MAS) * (200 / n) : 0;                // counts per detector pixel per view (study calibration)
  const srcs = [...Array(n).keys()].map(i => 2 * Math.PI * Math.round(i * N_POS / n) / N_POS);
  const mmW = c.grid.dx * c.grid.shape[0], mmH = c.grid.dx * c.grid.shape[1];
  const sino = $("#c-sino"), gS = sino.getContext("2d"), prof = $("#c-prof"), gP = prof.getContext("2d");
  const ax = $("#c-ax"), gA = ax.getContext("2d"), cor = $("#c-cor"), gC = cor.getContext("2d");
  const corCanvas = document.createElement("canvas"); corCanvas.width = D.W; corCanvas.height = nz; corCanvas.getContext("2d").putImageData(D.cor, 0, 0);
  const sinoImg = gS.createImageData(NBINS, n); let lastRot = -1, fired = 0, recent = [], revealed = -1, lastProfile = null;
  gA.fillStyle = gC.fillStyle = "#000"; gA.fillRect(0, 0, ax.width, ax.height); gC.fillRect(0, 0, cor.width, cor.height);
  const d = c.dose; const t0 = performance.now();
  const frame = now => {
    if (SC.stop) return endScan();
    const t = (now - t0) / 1000 * speed, rot = Math.min(nRot - 1, Math.floor(t / (rotS + stepS))), tin = t - rot * (rotS + stepS), beam = tin < rotS && t < total;
    if (rot !== lastRot) { lastRot = rot; fired = 0; sinoImg.data.fill(0); }
    const kc = Math.max(0, Math.min(nz - 1, rot * 6));
    // fire every source due in this frame
    const due = beam ? Math.min(n, Math.floor(tin / rotS * n) + 1) : (t < total ? n : n);
    let theta = null;
    while (fired < due) {
      theta = srcs[fired]; const p = project(D.mu[kc], D.MW, D.MH, D.pix, theta), row = fired;
      const vals = new Float32Array(NBINS);
      for (let b = 0; b < NBINS; b++) { let q = p[b]; if (I0 > 0) { const N = I0 * Math.exp(-q); q = -Math.log(Math.max(1, N + Math.sqrt(N) * gauss()) / I0); } vals[b] = q;
        const v = Math.max(0, Math.min(255, q / 7 * 255)), o = 4 * (row * NBINS + b); sinoImg.data[o] = v * 0.85; sinoImg.data[o + 1] = v * 0.95; sinoImg.data[o + 2] = v; sinoImg.data[o + 3] = 255; }
      lastProfile = vals; recent.push([theta, 0]); fired++;
    }
    recent = recent.map(([a, g]) => [a, g + 0.08 * speed]).filter(([, g]) => g < 1).slice(-40);
    drawRing({ n, rot: rot + 1, beam, theta: beam ? theta ?? srcs[Math.max(0, fired - 1)] : null, recent, img: D.imgs[kc], mmW, mmH, tableMoving: !beam && t < total });
    // sinogram (rows = sources fired so far in this rotation)
    const tmp = document.createElement("canvas"); tmp.width = NBINS; tmp.height = n; tmp.getContext("2d").putImageData(sinoImg, 0, 0);
    gS.fillStyle = "#000"; gS.fillRect(0, 0, sino.width, sino.height); gS.imageSmoothingEnabled = n < 100 ? false : true; gS.drawImage(tmp, 40, 30, sino.width - 60, sino.height - 50);
    gS.fillStyle = "#8a97a8"; gS.font = "600 18px Inter, Segoe UI, sans-serif"; gS.fillText(`line integrals · ${n} sources × 30 modules (central row)`, 40, 22);
    gS.save(); gS.translate(26, sino.height / 2); gS.rotate(-Math.PI / 2); gS.textAlign = "center"; gS.fillText("source", 0, 0); gS.restore();
    // detector profile of the latest firing
    gP.fillStyle = "#000"; gP.fillRect(0, 0, prof.width, prof.height);
    if (lastProfile) { gP.strokeStyle = "#7fd4ff"; gP.lineWidth = 2; gP.shadowColor = "#3fb6ff"; gP.shadowBlur = 8; gP.beginPath();
      lastProfile.forEach((q, b) => { const x = 40 + b / (NBINS - 1) * (prof.width - 60), y = prof.height - 30 - Math.exp(-q) * (prof.height - 60); b ? gP.lineTo(x, y) : gP.moveTo(x, y); }); gP.stroke(); gP.shadowBlur = 0; }
    gP.fillStyle = "#8a97a8"; gP.font = "600 18px Inter, Segoe UI, sans-serif"; gP.fillText(`detector reading of the latest pulse ${I0 ? `· ${Math.round(I0).toLocaleString()} photons per pixel in air` : "· noise-free"}`, 40, 24);
    // reconstruction reveal: slices covered by completed rotations
    const done = t >= total ? nz - 1 : Math.min(nz - 1, rot * 6 + (beam ? 0 : 6));
    if (done > revealed) { revealed = done; gA.drawImage(D.imgs[Math.min(revealed, nz - 1)] || D.imgs[0], 0, 0, ax.width, ax.height);
      gC.fillStyle = "#000"; gC.fillRect(0, 0, cor.width, cor.height); const rows = revealed + 1, sh = cor.height / nz;
      gC.drawImage(corCanvas, 0, nz - rows, D.W, rows, 0, cor.height - rows * sh, cor.width, rows * sh);
      gC.fillStyle = "rgba(255,211,107,.8)"; gC.fillRect(0, cor.height - rows * sh - 2, cor.width, 2); }
    // meters
    const f = Math.min(1, t / total);
    if (d) { $("#m-ctdi").innerHTML = `${(d.ctdivol_mGy * mas * f).toFixed(2)} <span class="u">mGy</span>`; $("#m-dlp").innerHTML = `${(d.dlp_mGycm * mas * f).toFixed(1)} <span class="u">mGy·cm</span>`; $("#m-e").innerHTML = `${(d.effective_mSv * mas * f).toFixed(2)} <span class="u">mSv</span>`; }
    $("#m-rot").textContent = `${rot + 1} / ${nRot}`; $("#m-table").textContent = `${(kc * c.grid.dz).toFixed(0)} mm of ${(nz * c.grid.dz).toFixed(0)} mm`;
    $("#m-time").textContent = `${Math.min(t, total).toFixed(1)} s of ${total.toFixed(1)} s (beam on ${(nRot * rotS).toFixed(1)} s)`;
    $("#m-prog").style.width = (100 * f) + "%";
    setPhase(beam ? "Sources firing" : (t < total ? "Table stepping" : "Done"), beam ? "Acquiring" : "", t < total ? "Reconstructing" : "Done", "");
    if (t < total) SC.raf = requestAnimationFrame(frame); else finishScan(c, arm, opts);
  };
  SC.raf = requestAnimationFrame(frame);
}
async function finishScan(c, arm, opts) {
  // settle on the finding: lesion slice in the bore and in the axial panel, ringed
  const k = c.lesion ? c.lesion.ijk[2] : c.thumb_slice, D = SC.D, im = D && D.imgs[k];
  drawRing({ n: armParse(arm).n, rot: 0, beam: false, img: im, mmW: c.grid.dx * c.grid.shape[0], mmH: c.grid.dx * c.grid.shape[1] });
  if (im) { const ax = $("#c-ax"), g = ax.getContext("2d"); g.drawImage(im, 0, 0, ax.width, ax.height);
    if (c.lesion) { const x = c.lesion.ijk[0] / c.grid.shape[0] * ax.width, y = c.lesion.ijk[1] / c.grid.shape[1] * ax.height, r = Math.max(14, (c.lesion.extent_mm?.[0] || 20) / c.grid.dx / c.grid.shape[0] * ax.width * 0.9);
      g.strokeStyle = "#ffd36b"; g.lineWidth = 2.5; g.setLineDash([6, 5]); g.beginPath(); g.arc(x, y, r, 0, 7); g.stroke(); g.setLineDash([]);
      g.fillStyle = "#ffd36b"; g.font = "600 15px Inter, Segoe UI, sans-serif"; g.fillText("finding", x + r + 6, y + 5); } }
  setPhase("Complete", "Complete", "Complete", "AI reading");
  await new Promise(r => setTimeout(r, 600));
  aiBars($("#s-ai"), c.ai[arm] || c.ai.reference, c.findings || []);
  setPhase("Complete", "Complete", "Complete", "Read complete");
  if ($("#s-autosend").value === "1" && !opts.noSend) {
    const ds = (S.cfg?.destinations || []).filter(d => String(d.auto_send) === "true");
    for (const d of ds) { try { await api("/api/send", { method: "POST", body: { sim_id: c.sim_id, series: `fbp_${arm}`, destination: d.name, trigger: "scan" } }); toast(`Images sent to ${d.name}`); } catch (e) { toast(`Send to ${d.name} failed: ${e.message}`, 8000); } }
  }
  endScan(); if (opts.onDone) opts.onDone();
}
function endScan() { SC.running = false; cancelAnimationFrame(SC.raf); $("#s-go").disabled = false; }
$("#s-go").onclick = () => startScan(); $("#s-stop").onclick = () => { SC.stop = true; };

/* ------------------------------------------------------------------ send queue */
async function refreshSend() {
  try {
    const js = await api("/api/jobs");
    $("#q-body").innerHTML = js.map(j => `<tr><td>${j.sim_id || "–"}</td><td>${j.series || ""} ${j.n_series ? `(${j.n_series})` : ""}</td><td>${j.destination || ""}</td>
      <td><div class="bar"><div style="width:${j.progress || 0}%"></div></div></td><td>${j.state}${j.error ? `<br><span style="color:var(--bad);font-size:12px">${j.error}: ${j.detail || ""}</span>` : ""}</td>
      <td>${j.state === "Running" || j.state === "Pending" ? `<button class="btn" data-j="${j.id}" data-a="cancel">Cancel</button>` : ""}${j.state === "Failure" ? `<button class="btn" data-j="${j.id}" data-a="resubmit">Retry</button>` : ""}</td></tr>`).join("") || `<tr><td colspan=6 class="sub">No transfers yet.</td></tr>`;
    $$("#q-body [data-j]").forEach(b => b.onclick = async () => { await api(`/api/jobs/${b.dataset.j}/${b.dataset.a}`, { method: "POST" }); refreshSend(); });
    const h = await api("/api/history");
    $("#h-body").innerHTML = h.slice(0, 200).map(x => `<tr><td>${x.time}</td><td>${x.sim_id}</td><td>${x.series} (${x.n_series})</td><td>${x.destination}</td><td>${x.trigger}</td></tr>`).join("") || `<tr><td colspan=5 class="sub">Nothing sent yet.</td></tr>`;
  } catch (e) { $("#q-body").innerHTML = `<tr><td colspan=6>${e.message}</td></tr>`; }
  $("#v-pat").innerHTML = S.patients.map(p => `<option>${p.sim_id}</option>`).join("");
  $("#v-dest").innerHTML = (S.cfg?.destinations || []).map(d => `<option>${d.name}</option>`).join("");
  if (S.view === "send") { clearTimeout(S._sendT); S._sendT = setTimeout(refreshSend, 2000); }
}
$("#v-go").onclick = async () => {
  $("#v-out").innerHTML = `<div class="sub">Querying…</div>`;
  try { const r = await api("/api/verify", { method: "POST", body: { sim_id: $("#v-pat").value, destination: $("#v-dest").value } });
    $("#v-out").innerHTML = r.series.length ? `<table><thead><tr><th>Series</th><th>Description</th><th>Images</th></tr></thead><tbody>${r.series.map(s => `<tr><td>${s.number}</td><td>${s.description}</td><td>${s.images ?? "?"}</td></tr>`).join("")}</tbody></table>` : `<div class="sub">${r.destination} holds no series for this patient.</div>`; }
  catch (e) { $("#v-out").innerHTML = `<div style="color:var(--bad)">${e.message}</div>`; }
};

/* ------------------------------------------------------------------ settings */
async function refreshSettings() {
  await refreshStatus(); const c = S.cfg;
  $("#d-body").innerHTML = c.destinations.map(d => `<tr><td><label><input type="radio" name="def" value="${d.name}" ${d.name === c.default_destination ? "checked" : ""}> <b>${d.name}</b></label></td>
    <td>${d.protocol === "dicom" ? "DICOM" : "DICOMweb"}</td><td>${d.protocol === "dicom" ? `${d.ae_title} @ ${d.host}:${d.port}` : d.url}</td><td>${String(d.auto_send) === "true" ? "yes" : "no"}</td>
    <td><button class="btn" data-test="${d.name}">Test</button> <span id="tr-${d.name}"></span></td><td><button class="btn" data-edit="${d.name}">Edit</button> <button class="btn danger" data-del="${d.name}">Delete</button></td></tr>`).join("") || `<tr><td colspan=6 class="sub">No destinations yet. Add your PACS below.</td></tr>`;
  $$("#d-body [data-test]").forEach(b => b.onclick = async () => { const s = $("#tr-" + b.dataset.test); s.textContent = "…"; const r = await api(`/api/destinations/${b.dataset.test}/test`, { method: "POST" }); s.innerHTML = r.ok ? `<span style="color:var(--ok)">✓ ${r.ms} ms</span>` : `<span style="color:var(--bad)" title="${(r.error || "").replace(/"/g, "'")}">✗ failed</span>`; });
  $$("#d-body [data-del]").forEach(b => b.onclick = async () => { if (confirm(`Delete destination ${b.dataset.del}?`)) { await api(`/api/destinations/${b.dataset.del}`, { method: "DELETE" }); refreshSettings(); } });
  $$("#d-body [data-edit]").forEach(b => b.onclick = () => { const d = c.destinations.find(x => x.name === b.dataset.edit); $$("#d-form [name]").forEach(i => i.value = d[i.name] ?? ""); $("#d-form [name=protocol]").onchange(); $("#d-form-title").textContent = "Edit destination"; });
  $$("#d-body [name=def]").forEach(r => r.onchange = async () => { await api(`/api/destinations/${r.value}/default`, { method: "PUT" }); refreshStatus(); });
  $("#d-ourae").textContent = c.calling_ae || "CTSIM";
  $("#t-rot").value = c.scan.rotation_s; $("#t-step").value = c.scan.table_step_s;
  const s = S.status || {}; const os = s.orthanc_stats || {};
  $("#o-kv").innerHTML = [["Status", s.orthanc_ok ? `running, Orthanc ${s.orthanc?.Version}` : "not reachable"], ["Patients / studies / series", `${os.CountPatients ?? "–"} / ${os.CountStudies ?? "–"} / ${os.CountSeries ?? "–"}`],
    ["Images", os.CountInstances ?? "–"], ["Disk used", os.TotalDiskSizeMB != null ? `${(os.TotalDiskSizeMB / 1024).toFixed(1)} GB` : "–"], ["Library import", s.import?.running ? `running ${s.import.done_series}/${s.import.total_series}` : (s.import?.error || "up to date")], ["Viewer for 3D Slicer (DICOMweb)", `${ORTHANC_PUBLIC}/dicom-web`]].map(([k, v]) => `<div>${k}</div><div>${v}</div>`).join("");
  $("#o-link").href = `${ORTHANC_PUBLIC}/ui/app/`;
}
$("#d-form [name=protocol]").onchange = () => { const web = $("#d-form [name=protocol]").value === "dicomweb"; $$("#d-form .p-dicom").forEach(e => e.classList.toggle("hidden", web)); $$("#d-form .p-web").forEach(e => e.classList.toggle("hidden", !web)); };
$("#d-clear").onclick = () => { $$("#d-form [name]").forEach(i => { if (i.tagName === "INPUT") i.value = ""; }); $("#d-form-title").textContent = "Add destination"; };
$("#d-save").onclick = async () => {
  const d = {}; $$("#d-form [name]").forEach(i => d[i.name] = i.value.trim()); d.auto_send = d.auto_send === "true";
  try { await api("/api/destinations", { method: "POST", body: d }); toast(`Saved ${d.name}. Press Test to check the connection.`); $("#d-clear").onclick(); refreshSettings(); } catch (e) { toast("Could not save: " + e.message, 8000); }
};
$("#t-save").onclick = async () => { await api("/api/config/scan", { method: "PUT", body: { rotation_s: +$("#t-rot").value, table_step_s: +$("#t-step").value } }); toast("Timing saved"); refreshStatus(); };
$("#o-import").onclick = async () => { await api("/api/import", { method: "POST" }); toast("Re-scanning the library for new images"); };

/* ------------------------------------------------------------------ kiosk + attract loop */
let idleT = 0;
$("#kiosk-btn").onclick = () => { S.kiosk = !S.kiosk; document.body.classList.toggle("kiosk", S.kiosk); if (S.kiosk) document.documentElement.requestFullscreen?.(); else document.exitFullscreen?.(); toast(S.kiosk ? "Kiosk mode: the idle loop starts after 2 minutes without input" : "Kiosk mode off"); };
["pointerdown", "keydown", "wheel", "touchstart"].forEach(ev => addEventListener(ev, () => { idleT = 0; if (S.attract) stopAttract(); }, { passive: true }));
setInterval(() => { idleT++; if (S.kiosk && !S.attract && !SC.running && idleT > (S.cfg?.kiosk?.attract_after_s || 120)) startAttract(); }, 1000);
async function startAttract() {
  S.attract = true; const cases = S.patients.filter(p => p.case_study); if (!cases.length) return;
  let i = 0;
  const next = async () => {
    if (!S.attract) return; const p = cases[i++ % cases.length];
    $("#attract-case").textContent = `${p.sim_id} · ${p.title}`; $("#attract").classList.remove("hidden");
    await new Promise(r => setTimeout(r, 4000)); if (!S.attract) return;
    $("#attract").classList.add("hidden"); await openPatient(p.sim_id, false); show("scan");
    $("#s-n").value = $("#s-n").options[0].value; $("#s-n").onchange();
    startScan({ noSend: true, onDone: () => setTimeout(next, 9000) });
  };
  next();
}
function stopAttract() { S.attract = false; SC.stop = true; $("#attract").classList.add("hidden"); }

/* ------------------------------------------------------------------ boot */
(async () => { await refreshStatus(); await loadPatients(); })();
