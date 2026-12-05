const $ = (id) => document.getElementById(id);

let currentJob = null;
let jobPayload = null;

function deviceValue() {
  const el = document.querySelector('input[name="device"]:checked');
  return el ? el.value : "Auto";
}

function setProgress(pct, msg) {
  $("progressBlock").classList.add("active");
  $("progressFill").style.width = `${Math.round(pct * 100)}%`;
  $("progressMsg").textContent = msg || "";
}

function showError(msg) {
  const box = $("errorBox");
  if (!msg) {
    box.classList.remove("visible");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.add("visible");
}

function renderLegend(items) {
  const ul = $("legendList");
  ul.innerHTML = "";
  for (const item of items) {
    const li = document.createElement("li");
    li.className = "legendItem";
    li.innerHTML = `<span class="swatch" style="background:${item.color}"></span><span>${item.label}</span>`;
    ul.appendChild(li);
  }
}

function colorForKey(legend, key) {
  const hit = legend.find((x) => x.key === key);
  return hit ? hit.color : "transparent";
}

function renderShares(track, legend) {
  const body = $("sharesBody");
  body.innerHTML = "";
  for (const item of legend) {
    if (!(item.key in track.share_pct)) continue;
    const tr = document.createElement("tr");
    const pct = track.share_pct[item.key];
    tr.innerHTML = `<td><span class="shareSwatch" style="background:${item.color}"></span>${item.label}</td><td>${pct.toFixed(2)}</td>`;
    body.appendChild(tr);
  }
}

function renderDownloads(trackId) {
  const wrap = $("downloads");
  wrap.innerHTML = "";
  if (!currentJob || !jobPayload?.tracks?.[trackId]) return;
  for (const f of jobPayload.tracks[trackId].files) {
    const a = document.createElement("a");
    a.className = "dlLink";
    a.href = f.url;
    a.download = f.name;
    a.textContent = f.name;
    wrap.appendChild(a);
  }
}

function showTrack(trackId) {
  if (!jobPayload?.tracks?.[trackId]) return;
  const track = jobPayload.tracks[trackId];
  $("overlayImg").src = track.overlay_url + "?t=" + Date.now();
  $("maskImg").src = track.mask_url + "?t=" + Date.now();
  renderShares(track, jobPayload.legend);
  renderDownloads(trackId);
}

function applyJob(data) {
  jobPayload = data;
  $("results").classList.add("visible");
  $("metaDevice").textContent = data.device;
  $("metaTracks").textContent = data.track_ids.join(", ");
  $("metaModel").textContent = data.model_path;

  const select = $("trackChoice");
  select.innerHTML = "";
  for (const tid of data.track_ids) {
    const opt = document.createElement("option");
    opt.value = tid;
    opt.textContent = `Track ${tid}`;
    select.appendChild(opt);
  }
  $("trackField").hidden = data.track_ids.length < 2;
  const active = data.active_track || data.track_ids[0];
  select.value = active;
  showTrack(active);
}

async function pollJob(jobId) {
  while (true) {
    const res = await fetch(`/api/jobs/${jobId}`);
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    setProgress(data.progress || 0, data.message || "");
    if (data.status === "error") throw new Error(data.error || "Run failed");
    if (data.status === "done") return data;
    await new Promise((r) => setTimeout(r, 350));
  }
}

async function startRun() {
  showError("");
  $("runBtn").disabled = true;
  setProgress(0, "Starting…");

  const fd = new FormData();
  fd.append("path_text", $("pathText").value.trim());
  fd.append("model_path", $("modelPath").value.trim());
  fd.append("device", deviceValue());
  fd.append("write_geotiff", $("writeGeotiff").checked ? "1" : "0");

  const files = $("fileInput").files;
  for (const f of files) fd.append("uploads", f);

  try {
    const res = await fetch("/api/jobs", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || res.statusText);
    }
    const { job_id } = await res.json();
    currentJob = job_id;
    const done = await pollJob(job_id);
    applyJob(done);
    setProgress(1, "Complete");
  } catch (e) {
    showError(e.message || String(e));
    setProgress(0, "Idle");
  } finally {
    $("runBtn").disabled = false;
  }
}

function wireFiles() {
  const input = $("fileInput");
  const drop = $("fileDrop");
  const list = $("fileList");

  function syncList() {
    const names = [...input.files].map((f) => f.name);
    list.textContent = names.length ? names.join(", ") : "No files selected";
  }

  input.addEventListener("change", syncList);
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("drag");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
    input.files = e.dataTransfer.files;
    syncList();
  });
}

async function boot() {
  const cfg = await fetch("/api/config").then((r) => r.json());
  $("modelPath").value = cfg.default_model;
  renderLegend(cfg.legend);
  if (cfg.samples?.length) {
    $("samples").hidden = false;
    $("samples").textContent = `Local L1B: ${cfg.samples.slice(0, 4).join(" · ")}${cfg.samples.length > 4 ? " …" : ""}`;
  }

  $("runBtn").addEventListener("click", startRun);
  $("trackChoice").addEventListener("change", (e) => showTrack(e.target.value));
  wireFiles();
}

boot();