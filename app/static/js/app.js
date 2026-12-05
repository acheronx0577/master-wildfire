const $ = (id) => document.getElementById(id);

let currentJob = null;
let jobPayload = null;
let legendConfig = [];
let appConfig = {};
let sliderPos = 50;
let compareMode = "slider";
let etaSeconds = 30;

const DL_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true"><path d="M12 3v12m0 0l4-4m-4 4l-4-4M4 17v2a2 2 0 002 2h12a2 2 0 002-2v-2"/></svg>`;

function deviceValue() {
  const el = document.querySelector('input[name="device"]:checked');
  return el ? el.value : "Auto";
}

function dataMode() {
  const el = document.querySelector('input[name="dataMode"]:checked');
  return el ? el.value : "sandcreek";
}

function friendlyPhase(pct) {
  if (pct < 0.2) return "Loading your imagery";
  if (pct < 0.65) return "Classifying smoke, clouds, and fire";
  if (pct < 1) return "Drawing your results";
  return "Done";
}

function setProgress(pct, _rawMsg) {
  const block = $("progressBlock");
  block.classList.add("active");
  $("progressFill").style.width = `${Math.round(pct * 100)}%`;
  $("progressPhase").textContent = friendlyPhase(pct);
  if (pct >= 1) {
    $("progressEta").textContent = "Finished — explore the compare slider";
  } else if (pct > 0) {
    const rem = Math.max(1, Math.round((1 - pct) * etaSeconds));
    $("progressEta").textContent = `About ${rem} seconds remaining (typical run ~${etaSeconds}s)`;
  } else {
    $("progressEta").textContent = "";
  }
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

function trackGlob(glob, trackId) {
  if (trackId === "all") return glob;
  return glob.replace("_*.hdf", `_${trackId}_*.hdf`);
}

function resolvePathForRun() {
  const custom = $("customPath").value.trim();
  if (custom) return custom;
  if (dataMode() === "upload") return "";
  const glob = appConfig.default_data_glob || "l1b/MASTERL1B_2668100_*.hdf";
  const track = $("runTrackChoice").value || "01";
  return trackGlob(glob, track);
}

function setSliderPosition(pct) {
  sliderPos = Math.max(5, Math.min(95, pct));
  const clip = $("overlayClip");
  const div = $("sliderDivider");
  if (clip) clip.style.clipPath = `inset(0 ${100 - sliderPos}% 0 0)`;
  if (div) {
    div.style.left = `${sliderPos}%`;
    div.setAttribute("aria-valuenow", String(Math.round(sliderPos)));
  }
}

function wireSlider() {
  const frame = $("sliderFrame");
  const divider = $("sliderDivider");
  if (!frame || !divider) return;

  let dragging = false;

  const posFromClient = (clientX) => {
    const rect = frame.getBoundingClientRect();
    return ((clientX - rect.left) / rect.width) * 100;
  };

  const onMove = (clientX) => {
    if (!dragging) return;
    setSliderPosition(posFromClient(clientX));
  };

  const start = (clientX) => {
    dragging = true;
    setSliderPosition(posFromClient(clientX));
  };

  const end = () => {
    dragging = false;
  };

  divider.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    divider.setPointerCapture(e.pointerId);
    start(e.clientX);
  });
  divider.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    onMove(e.clientX);
  });
  divider.addEventListener("pointerup", end);
  divider.addEventListener("pointercancel", end);

  frame.addEventListener("pointerdown", (e) => {
    if (e.target === divider || divider.contains(e.target)) return;
    divider.setPointerCapture(e.pointerId);
    start(e.clientX);
    dragging = true;
  });
  frame.addEventListener("pointermove", (e) => onMove(e.clientX));
  frame.addEventListener("pointerup", end);
}

function setCompareMode(mode) {
  compareMode = mode;
  $("viewSlider").classList.toggle("active", mode === "slider");
  $("viewSide").classList.toggle("active", mode === "side");
  if (jobPayload) {
    $("sliderView").hidden = mode !== "slider";
    $("sideView").hidden = mode !== "side";
  }
}

function renderClassPanel(track, legend) {
  const bar = $("stackBar");
  const grid = $("classGrid");
  bar.innerHTML = "";
  grid.innerHTML = "";

  const rows = [];
  for (const item of legend) {
    if (!(item.key in track.share_pct)) continue;
    const pct = track.share_pct[item.key];
    if (pct <= 0) continue;
    rows.push({ ...item, pct });
  }

  for (const row of rows) {
    const seg = document.createElement("span");
    seg.className = "stackSeg";
    seg.style.width = `${row.pct}%`;
    seg.style.background = row.color;
    const title = row.title || row.label;
    seg.title = `${title}: ${row.pct.toFixed(2)}%`;
    bar.appendChild(seg);
  }

  for (const row of rows) {
    const title = row.title || row.label;
    const help = row.help || "";
    const li = document.createElement("li");
    li.className = "classRow";
    li.innerHTML = `<span class="swatch" style="background:${row.color}"></span>
      <div class="classText">
        <span class="name">${title}</span>
        ${help ? `<span class="classHelp">${help}</span>` : ""}
      </div>
      <span class="pct">${row.pct.toFixed(1)}%</span>`;
    grid.appendChild(li);
  }
}

function renderDownloads(trackId) {
  const wrap = $("dlIcons");
  const menu = $("dlMenu");
  const menuList = $("dlMenuList");
  wrap.innerHTML = "";
  menuList.innerHTML = "";
  if (!jobPayload?.tracks?.[trackId]) {
    menu.hidden = true;
    return;
  }
  const files = jobPayload.tracks[trackId].files;
  for (const f of files) {
    const icon = document.createElement("a");
    icon.className = "iconBtn";
    icon.href = f.url;
    icon.download = f.name;
    icon.title = `Download ${f.name}`;
    icon.innerHTML = DL_ICON;
    wrap.appendChild(icon);

    const row = document.createElement("a");
    row.href = f.url;
    row.download = f.name;
    row.textContent = f.name;
    menuList.appendChild(row);
  }
  menu.hidden = files.length === 0;
}

function updateStatChips(data) {
  $("chipIdle").hidden = true;
  $("chipDevice").hidden = false;
  $("chipTracks").hidden = false;
  $("chipModel").hidden = false;
  $("chipDevice").textContent = `Device: ${data.device || "cpu"}`;
  $("chipTracks").textContent = `Tracks: ${data.track_ids.join(", ")}`;
  const modelShort = data.model_path.split("/").slice(-2).join("/");
  $("chipModel").textContent =
    window.innerWidth < 900 ? "Model loaded" : modelShort;
  $("chipModel").title = data.model_path;
}

function showTrack(trackId) {
  if (!jobPayload?.tracks?.[trackId]) return;
  const track = jobPayload.tracks[trackId];
  const bust = `?t=${Date.now()}`;
  const overlay = track.overlay_url + bust;
  const mask = track.mask_url + bust;

  $("overlayImg").src = overlay;
  $("maskImg").src = mask;
  $("overlayImgSide").src = overlay;
  $("maskImgSide").src = mask;

  $("comparePlaceholder").hidden = true;
  $("sliderView").hidden = compareMode !== "slider";
  $("sideView").hidden = compareMode !== "side";
  setSliderPosition(sliderPos);

  renderClassPanel(track, jobPayload.legend);
  renderDownloads(trackId);
}

function applyJob(data) {
  jobPayload = data;
  currentJob = data.job_id || currentJob;
  updateStatChips(data);

  const select = $("trackChoice");
  select.innerHTML = "";
  for (const tid of data.track_ids) {
    const opt = document.createElement("option");
    opt.value = tid;
    opt.textContent = `Track ${tid}`;
    select.appendChild(opt);
  }
  $("resultTrackField").hidden = data.track_ids.length < 2;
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
  if (!appConfig.model_ready) {
    showError(
      `The classifier model is not set up yet. Open a terminal in this repo and run: ${appConfig.model_setup_command}`,
    );
    return;
  }

  $("runBtn").disabled = true;
  $("comparePlaceholder").hidden = false;
  $("sliderView").hidden = true;
  $("sideView").hidden = true;
  $("dlIcons").innerHTML = "";
  setProgress(0.02, "");

  const path = resolvePathForRun();
  const fd = new FormData();
  fd.append("path_text", path);
  fd.append("model_path", $("modelPath").value.trim());
  fd.append("device", deviceValue());
  fd.append("write_geotiff", $("writeGeotiff").checked ? "1" : "0");
  if (dataMode() === "upload") {
    for (const f of $("fileInput").files) fd.append("uploads", f);
    if (!$("fileInput").files.length) {
      showError("Please add at least one L1B file to upload, or switch back to the Sand Creek sample.");
      $("runBtn").disabled = false;
      setProgress(0, "");
      return;
    }
  }

  try {
    const res = await fetch("/api/jobs", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || res.statusText || "Could not start run");
    }
    const { job_id } = await res.json();
    currentJob = job_id;
    const done = await pollJob(job_id);
    done.job_id = job_id;
    applyJob(done);
    setProgress(1, "");
  } catch (e) {
    showError(e.message || String(e));
    setProgress(0, "");
  } finally {
    $("runBtn").disabled = false;
  }
}

function wireDataMode() {
  const sync = () => {
    const upload = dataMode() === "upload";
    $("fileDrop").hidden = !upload;
  };
  document.querySelectorAll('input[name="dataMode"]').forEach((el) => {
    el.addEventListener("change", sync);
  });
  sync();
}

function wireFiles() {
  const input = $("fileInput");
  const drop = $("fileDrop");
  const list = $("fileList");
  const syncList = () => {
    const n = input.files.length;
    list.textContent = n ? `${n} file${n > 1 ? "s" : ""} selected` : "No files yet";
  };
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

function fillRunTracks(tracks) {
  const sel = $("runTrackChoice");
  sel.innerHTML = "";
  const preferred = tracks.includes("01") ? "01" : tracks[0];
  for (const tid of tracks) {
    const opt = document.createElement("option");
    opt.value = tid;
    opt.textContent =
      tid === preferred ? `Track ${tid} (recommended, ~30 sec)` : `Track ${tid}`;
    if (tid === preferred) opt.selected = true;
    sel.appendChild(opt);
  }
  const all = document.createElement("option");
  all.value = "all";
  all.textContent = "All tracks (slower)";
  sel.appendChild(all);
}

function showModelBanner(cfg) {
  const banner = $("modelBanner");
  if (cfg.model_ready) {
    banner.hidden = true;
    return;
  }
  banner.hidden = false;
  banner.textContent = `First-time setup: run ${cfg.model_setup_command} in this folder to build the model (a few minutes on CPU).`;
}

async function boot() {
  appConfig = await fetch("/api/config").then((r) => r.json());
  legendConfig = appConfig.legend;
  etaSeconds = appConfig.eta_seconds || 30;
  $("modelPath").value = appConfig.default_model;
  $("pathText").value = appConfig.default_data_glob;
  fillRunTracks(appConfig.sand_creek_tracks || ["01"]);
  showModelBanner(appConfig);
  if (appConfig.samples?.length) {
    $("samplesDetails").hidden = false;
    $("samplesList").textContent = appConfig.samples.join("\n");
  }

  $("runBtn").addEventListener("click", startRun);
  $("trackChoice").addEventListener("change", (e) => showTrack(e.target.value));
  $("viewSlider").addEventListener("click", () => setCompareMode("slider"));
  $("viewSide").addEventListener("click", () => setCompareMode("side"));
  wireFiles();
  wireDataMode();
  wireSlider();
  setCompareMode("slider");
}

boot();