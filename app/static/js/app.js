/* Smoke & Fire Map — v3 UI wired to FastAPI */
(() => {
  const q = new URLSearchParams(location.search);
  const body = document.body;
  const root = document.documentElement;
  const $ = (s) => document.querySelector(s);
  const stage = $(".stage");
  const tracks = [...document.querySelectorAll(".track")];
  const handle = $(".handle");
  const layers = [...document.querySelectorAll(".layer")];
  const imgs = [...document.querySelectorAll(".img-layer")];
  const NAMES = { true: "True colour", ir: "Infrared", heat: "Heat", labels: "Labels" };
  const STEP_LABELS = [
    "Getting the map maker ready",
    "Reading the flight file",
    "Measuring every pixel",
    "Labelling every pixel",
    "Saving your maps",
  ];

  let config = null;
  let job = null;
  let layerPack = null;
  let pickedFile = null;
  let L = "true";
  let R = "labels";
  let view = "compare";
  let picking = null;
  let M_PX = 34.52;
  let FIRE = { x: 0.36, y: 0.62 };
  let vert = false;
  let wide = true;
  let zoom = 1;
  let cx = 0.5;
  let cy = 0.5;
  let s = 1;
  let MW = 3080;
  let MH = 1180;

  body.dataset.state = "idle";
  body.dataset.source = "sample";
  if (q.has("nomotion")) body.classList.add("nomotion");

  function shortName(name) {
    if (!name || name.length <= 42) return name || "";
    return `${name.slice(0, 28)}…${name.slice(-8)}`;
  }

  function formatElapsed(sec) {
    const m = Math.floor(sec / 60);
    const s2 = sec % 60;
    return `${m}:${String(s2).padStart(2, "0")}`;
  }

  function setProgress(p) {
    root.style.setProperty("--p", String(Math.max(0, Math.min(1, p))));
  }

  function layerSrc(kind) {
    if (layerPack && layerPack[kind]) {
      const layer = layerPack[kind];
      if (vert) return layer.v_webp || layer.v_png;
      return kind === "classes" ? layer.png : layer.webp || layer.png;
    }
    const ext = kind === "classes" ? "png" : "webp";
    return `/static/img/map-${kind}${vert ? "-v" : ""}.${ext}`;
  }

  function refreshImages() {
    imgs.forEach((im) => {
      const src = layerSrc(im.dataset.src);
      if (im.getAttribute("src") !== src) im.setAttribute("src", src);
    });
    const mini = $(".img-mini");
    if (mini) {
      const miniUrl =
        job?.tracks?.[job.active_track]?.mini_url || config?.idle_layers?.mini || "/static/img/map-mini.png";
      if (mini.getAttribute("src") !== miniUrl) mini.setAttribute("src", miniUrl);
    }
    if (config?.thumbs) {
      const map = { true: "photo", ir: "swir", heat: "thermal", labels: "classes" };
      lm.querySelectorAll(".lopt").forEach((btn) => {
        const img = btn.querySelector("img");
        const k = map[btn.dataset.layer];
        if (img && k) {
          const t =
            job?.tracks?.[job.active_track]?.layers?.[k]?.thumb || config.thumbs[k];
          if (t) img.src = t;
        }
      });
    }
  }

  function mode() {
    wide = innerWidth >= 1000 && innerHeight >= 620;
    vert = !wide && innerWidth < innerHeight;
    body.classList.toggle("wide", wide);
    body.classList.toggle("compact", !wide);
    const grid = job?.tracks?.[job.active_track]?.grid || config?.idle_grid;
    if (grid) {
      MW = vert ? grid.mh : grid.mw;
      MH = vert ? grid.mw : grid.mh;
      M_PX = grid.m_px;
      FIRE = grid.fire;
    } else {
      [MW, MH] = vert ? [1180, 3080] : [3080, 1180];
    }
    refreshImages();
    tracks.forEach((t) => {
      t.style.width = `${MW}px`;
      t.style.height = `${MH}px`;
    });
    root.style.setProperty("--north", vert ? "90deg" : "0deg");
    $(".north").setAttribute("aria-label", vert ? "North is to the right" : "North is up");
    $(".flight").textContent = vert ? "Flew top → bottom (west → east)" : "Flew west → east";
    if (!wide) root.style.setProperty("--dock-h", `${$(".dock").offsetHeight}px`);
    body.classList.toggle("grid", view === "grid");
  }

  function layout() {
    const st = body.dataset.state;
    const done = st === "done";
    if (!wide) {
      const g = done && view === "grid" ? 2 : 1;
      const sh = done
        ? Math.round((innerWidth / g) * (MH / MW)) * g + (g - 1) * 4
        : Math.round(innerHeight * (st === "idle" ? 0.5 : 0.34));
      root.style.setProperty("--stage-h", `${sh}px`);
    }
    root.style.setProperty("--band-h", `${$(".band").offsetHeight}px`);
    const grid = done && view === "grid";
    let sw = stage.clientWidth;
    let sh = wide
      ? done
        ? innerHeight - $(".band").offsetHeight
        : innerHeight
      : parseFloat(getComputedStyle(root).getPropertyValue("--stage-h"));
    if (grid) {
      const gt = wide ? $(".nav").offsetHeight : 0;
      const avail = wide ? sh - gt - 64 : sh;
      sw = (sw - 4) / 2;
      sh = (avail - 4) / 2;
      root.style.setProperty("--gt", `${gt}px`);
      root.style.setProperty("--tw", `${sw}px`);
      root.style.setProperty("--th", `${sh}px`);
    }
    let x;
    let y;
    if (done) {
      const fit = Math.min(sw / MW, sh / MH);
      s = fit * zoom;
      const fx = vert ? 1 - FIRE.y : FIRE.x;
      const fy = vert ? FIRE.x : FIRE.y;
      if (grid && wide) root.style.setProperty("--mapbar-h", "64px");
      if (zoom > 1) {
        if (cx === 0.5) cx = fx;
        if (cy === 0.5) cy = fy;
      }
      x = sw / 2 - cx * MW * s;
      y = sh / 2 - cy * MH * s;
      if (MW * s > sw) x = Math.min(0, Math.max(sw - MW * s, x));
      else x = (sw - MW * s) / 2;
      if (MH * s > sh) y = Math.min(0, Math.max(sh - MH * s, y));
      else y = (sh - MH * s) / 2;
      const top = Math.max(0, y);
      const h = Math.min(sh, y + MH * s) - top;
      root.style.setProperty("--img-top", `${top}px`);
      root.style.setProperty("--img-h", `${h}px`);
      if (!grid) root.style.setProperty("--mapbar-h", `${Math.max(56, sh - (top + h))}px`);
      root.style.setProperty(
        "--handle-y",
        vert ? `${Math.min(innerHeight * 0.42, top + h / 2)}px` : `${top + h / 2}px`
      );
      root.style.setProperty("--km10", `${(10000 / M_PX) * s}px`);
      $(".zlabel").textContent = zoom === 1 ? "Whole track" : `${Math.round(zoom * 100)}%`;
      body.classList.toggle("zoomed", zoom > 1);
      miniBox(x, y, sw, sh);
    } else {
      s = Math.max(sw / MW, sh / MH) * 1.18;
      const fx = vert ? 0.5 : 0.42;
      const fy = vert ? 0.4 : 0.5;
      x = Math.min(0, Math.max(sw - MW * s, sw / 2 - fx * MW * s));
      y = Math.min(0, Math.max(sh - MH * s, sh / 2 - fy * MH * s));
    }
    tracks.forEach((t) => {
      t.style.transform = `translate3d(${x}px,${y}px,0) scale(${s})`;
    });
  }

  function miniBox(x, y, sw, sh) {
    const img = $(".img-mini");
    const b = $(".minimap-box");
    const k = img.clientWidth / MW;
    b.style.left = `${img.offsetLeft + Math.max(0, -x / s) * k}px`;
    b.style.top = `${img.offsetTop + Math.max(0, -y / s) * k}px`;
    b.style.width = `${Math.min(MW, sw / s) * k}px`;
    b.style.height = `${Math.min(MH, sh / s) * k}px`;
  }

  function setSplit(p) {
    p = Math.max(0, Math.min(100, p));
    root.style.setProperty("--split", p);
    handle.setAttribute("aria-valuenow", String(Math.round(p)));
    handle.setAttribute(
      "aria-valuetext",
      `${Math.round(p)}% ${NAMES[L]}, ${100 - Math.round(p)}% ${NAMES[R]}`
    );
  }

  let drag = false;
  handle.addEventListener("pointerdown", (e) => {
    drag = true;
    body.classList.add("dragging");
    handle.setPointerCapture(e.pointerId);
  });
  handle.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const r = stage.getBoundingClientRect();
    setSplit(((e.clientX - r.left) / r.width) * 100);
  });
  handle.addEventListener("pointerup", () => {
    drag = false;
    body.classList.remove("dragging");
  });
  handle.addEventListener("keydown", (e) => {
    const v = +handle.getAttribute("aria-valuenow");
    const st = e.shiftKey ? 10 : 2;
    const k = {
      ArrowLeft: v - st,
      ArrowDown: v - st,
      ArrowRight: v + st,
      ArrowUp: v + st,
      Home: 0,
      End: 100,
      PageDown: v - 10,
      PageUp: v + 10,
    }[e.key];
    if (k === undefined) return;
    e.preventDefault();
    setSplit(k);
  });

  const setZoomLevel = (z) => {
    zoom = Math.max(1, Math.min(8, z));
    if (zoom === 1) {
      cx = 0.5;
      cy = 0.5;
    }
    layout();
  };
  $("#zoomIn").addEventListener("click", () => setZoomLevel(zoom * 2));
  $("#zoomOut").addEventListener("click", () => setZoomLevel(zoom / 2));
  stage.addEventListener(
    "wheel",
    (e) => {
      if (wide && body.dataset.state === "done" && (e.ctrlKey || zoom > 1)) {
        e.preventDefault();
        if (e.ctrlKey) setZoomLevel(zoom * (e.deltaY < 0 ? 1.25 : 0.8));
        else {
          cx += e.deltaX / (MW * s);
          cy += e.deltaY / (MH * s);
          layout();
        }
      }
    },
    { passive: false }
  );
  $(".minimap-strip").addEventListener("click", (e) => {
    const r = $(".img-mini").getBoundingClientRect();
    cx = (e.clientX - r.left) / r.width;
    cy = (e.clientY - r.top) / r.height;
    layout();
  });
  $(".minimap-strip").addEventListener("keydown", (e) => {
    const d = {
      ArrowLeft: [-0.05, 0],
      ArrowRight: [0.05, 0],
      ArrowUp: [0, -0.05],
      ArrowDown: [0, 0.05],
    }[e.key];
    if (!d) return;
    e.preventDefault();
    cx += d[0];
    cy += d[1];
    layout();
  });

  const menu = $("#dlMenu");
  function toggleDl(open, opener) {
    body.classList.toggle("dl-open", open);
    menu.inert = !open;
    ["#dlBtn", "#dlBtn2"].forEach((id) => $(id).setAttribute("aria-expanded", open));
    if (open) menu.querySelector("a")?.focus();
    else (opener || $(wide ? "#dlBtn" : "#dlBtn2")).focus();
  }
  menu.inert = true;
  document.addEventListener("pointerdown", (e) => {
    if (picking && !e.target.closest(".viewbar")) openPicker(null);
  });
  ["#dlBtn", "#dlBtn2"].forEach((id) =>
    $(id).addEventListener("click", (e) => toggleDl(!body.classList.contains("dl-open"), e.currentTarget))
  );
  menu.addEventListener("keydown", (e) => {
    if (e.key === "Escape") toggleDl(false);
  });

  const own = $("#ownData");
  const ownBtn = $("#ownDataBtn");
  const fileInput = $("#fileInput");

  function openOwn(v, silent) {
    own.classList.toggle("open", v);
    own.inert = !v;
    ["main", ".nav", ".dock"].forEach((sel) => $(sel).inert = v);
    if (v) own.querySelector(body.dataset.source === "file" ? ".opt-file" : ".opt-sample").focus();
    else if (!silent) ownBtn.focus();
  }

  function syncSourceUi() {
    const isFile = body.dataset.source === "file";
    own.querySelectorAll("[role=radio]").forEach((r) => {
      const on = r.classList.contains(isFile ? "opt-file" : "opt-sample");
      r.setAttribute("aria-checked", on);
    });
    document.querySelectorAll(".own-file").forEach((el) => {
      el.hidden = !isFile || !pickedFile;
    });
    if (pickedFile) {
      document.querySelectorAll(".file-name").forEach((el) => {
        el.textContent = shortName(pickedFile.name);
      });
    }
  }

  ownBtn.addEventListener("click", () => openOwn(true));
  $("#ownClose").addEventListener("click", () => openOwn(false));
  own.querySelector(".opt-sample").addEventListener("click", () => {
    body.dataset.source = "sample";
    pickedFile = null;
    fileInput.value = "";
    syncSourceUi();
  });
  own.querySelector(".opt-file").addEventListener("click", () => {
    fileInput.click();
  });
  fileInput.addEventListener("change", () => {
    const f = fileInput.files?.[0];
    if (!f) return;
    pickedFile = f;
    body.dataset.source = "file";
    syncSourceUi();
  });
  own.addEventListener("keydown", (e) => {
    if (e.key === "Escape") openOwn(false);
    if (e.key !== "Tab") return;
    const f = [...own.querySelectorAll("button,select,summary")].filter((el) => el.offsetParent);
    const i = f.indexOf(document.activeElement);
    if (e.shiftKey && i <= 0) {
      f[f.length - 1].focus();
      e.preventDefault();
    } else if (!e.shiftKey && i === f.length - 1) {
      f[0].focus();
      e.preventDefault();
    }
  });

  function applyLayers() {
    layers.forEach((el) => {
      el.classList.toggle("is-left", el.dataset.layer === L);
      el.classList.toggle("is-right", el.dataset.layer === R);
    });
    $("#pickL .vname").textContent = NAMES[L];
    $("#pickR .vname").textContent = NAMES[R];
    $(".h-left").textContent = NAMES[L];
    $(".h-right").textContent = NAMES[R];
    $("#stage").setAttribute(
      "aria-label",
      view === "grid"
        ? "Sand Creek: all four pictures, north up"
        : `Sand Creek: ${NAMES[L]} on the left, ${NAMES[R]} on the right, north up`
    );
    document.querySelectorAll(".vm").forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === view));
    body.classList.toggle("grid", view === "grid");
  }

  const lm = $("#layerMenu");
  lm.inert = true;
  function openPicker(side, opener) {
    picking = side;
    const open = !!side;
    body.classList.toggle("lm-open", open);
    lm.inert = !open;
    ["#pickL", "#pickR"].forEach((id) =>
      $(id).setAttribute("aria-expanded", open && (side === "L") === (id === "#pickL"))
    );
    if (!open) {
      if (opener) opener.focus();
      return;
    }
    $("#layerMenuTitle").textContent = side === "L" ? "Left side shows" : "Right side shows";
    const cur = side === "L" ? L : R;
    const other = side === "L" ? R : L;
    lm.querySelectorAll(".lopt").forEach((b) => {
      b.setAttribute("aria-checked", b.dataset.layer === cur);
      b.setAttribute("aria-disabled", b.dataset.layer === other);
    });
    if (wide) {
      const vb = $(".viewbar").getBoundingClientRect();
      const br = $(side === "L" ? "#pickL" : "#pickR").getBoundingClientRect();
      root.style.setProperty(
        "--lm-x",
        `${Math.min(br.left - vb.left, innerWidth - vb.left - lm.offsetWidth - 16)}px`
      );
    }
    lm.querySelector(".lopt[aria-checked=true]")?.focus();
  }
  $("#pickL").addEventListener("click", (e) => openPicker(picking === "L" ? null : "L", e.currentTarget));
  $("#pickR").addEventListener("click", (e) => openPicker(picking === "R" ? null : "R", e.currentTarget));
  lm.addEventListener("click", (e) => {
    const b = e.target.closest(".lopt");
    if (!b || b.getAttribute("aria-disabled") === "true") return;
    const opener = $(picking === "L" ? "#pickL" : "#pickR");
    body.classList.add("swap");
    if (picking === "L") L = b.dataset.layer;
    else R = b.dataset.layer;
    applyLayers();
    requestAnimationFrame(() => body.classList.remove("swap"));
    openPicker(null, opener);
  });
  lm.addEventListener("keydown", (e) => {
    const items = [...lm.querySelectorAll(".lopt")];
    const i = items.indexOf(document.activeElement);
    if (e.key === "Escape") {
      e.preventDefault();
      openPicker(null, $(picking === "L" ? "#pickL" : "#pickR"));
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      items[(i + 1) % items.length].focus();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      items[(i + items.length - 1) % items.length].focus();
    } else if (e.key === "Home") {
      e.preventDefault();
      items[0].focus();
    } else if (e.key === "End") {
      e.preventDefault();
      items[items.length - 1].focus();
    } else if (e.key === "Tab") openPicker(null);
  });
  document.querySelectorAll(".vm").forEach((b) =>
    b.addEventListener("click", () => {
      view = b.dataset.mode;
      openPicker(null);
      applyLayers();
      mode();
      layout();
    })
  );
  addEventListener("keydown", (e) => {
    if (body.dataset.state !== "done" || e.target.closest("input,select,textarea,.own")) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = { 1: "true", 2: "ir", 3: "heat", 4: "labels" }[e.key];
    if (k && k !== R) {
      R = k;
      applyLayers();
    }
    if (e.key === "g" || e.key === "G") {
      view = view === "grid" ? "compare" : "grid";
      applyLayers();
      mode();
      layout();
    }
  });

  function fillBand(summary) {
    if (!summary) return;
    $(".stat-num").innerHTML = `${summary.stat_num}<span>%</span>`;
    $(".stat-text").textContent = summary.stat_text;
    const share = $(".share");
    share.innerHTML = "";
    for (const row of summary.share_bar) {
      const span = document.createElement("span");
      span.style.setProperty("--w", row.pct);
      span.style.setProperty("--c", row.color);
      share.appendChild(span);
    }
    const ul = $(".groups");
    ul.innerHTML = "";
    for (const g of summary.groups) {
      const li = document.createElement("li");
      li.className = "g";
      const swatches = g.colors
        .map((c, i) => `<span class="sw${i ? " sw-in" : ""}" style="--c:${c}"></span>`)
        .join("");
      li.innerHTML = `<p class="g-head">${swatches}<span class="g-name">${g.name}</span><b>${g.pct}%</b></p><p class="g-sub">${g.sub}</p>`;
      ul.appendChild(li);
    }
    $(".caveat").textContent = summary.caveat;
  }

  function fillDownloads(list) {
    menu.innerHTML = "";
    for (const row of list || []) {
      const a = document.createElement("a");
      a.setAttribute("role", "menuitem");
      a.href = row.url;
      a.download = "";
      a.innerHTML = `<span>${row.label}</span><span class="mono-sm">${row.fmt}</span>`;
      menu.appendChild(a);
    }
  }

  function updateRunning(j) {
    $(".run-num").textContent = formatElapsed(j.elapsed_s || 0);
    $(".run-meta").textContent = `Stage ${j.stage || 1} of ${j.stage_total || 5} · Track ${j.track_index || 1} of ${
      j.track_total || 1
    }`;
    const steps = [...document.querySelectorAll(".run-steps li")];
    steps.forEach((li, i) => {
      li.classList.remove("done", "now");
      if (i + 1 < (j.stage || 1)) li.classList.add("done");
      else if (i + 1 === (j.stage || 1)) {
        li.classList.add("now");
        li.setAttribute("aria-current", "step");
      } else li.removeAttribute("aria-current");
      li.textContent = STEP_LABELS[i];
    });
    setProgress(j.progress ?? 0);
  }

  function showError(kind, message, fileHint) {
    if (kind === "model_missing") {
      body.dataset.state = "error-model";
      return;
    }
    body.dataset.state = "error-file";
    $(".err-file .err-p").textContent = message || "We can’t read that file.";
    if (fileHint) $(".err-file .err-p").textContent = `“${shortName(fileHint)}” is empty or isn’t a NASA flight photo file. Pick another file, or go back to the Sand Creek sample.`;
    layout();
  }

  async function preloadTrack(track) {
    const urls = [];
    for (const key of ["photo", "swir", "thermal", "classes"]) {
      const layer = track.layers[key];
      urls.push(layer.png, layer.v_png);
      if (layer.webp) urls.push(layer.webp, layer.v_webp);
    }
    urls.push(track.mini_url);
    await Promise.all(
      urls.map(
        (u) =>
          new Promise((resolve, reject) => {
            const im = new Image();
            im.onload = resolve;
            im.onerror = reject;
            im.src = u;
          })
      )
    );
  }

  async function pollJob(id) {
    while (true) {
      const res = await fetch(`/api/jobs/${id}`);
      const data = await res.json();
      job = data;
      if (data.status === "running") {
        updateRunning(data);
        await new Promise((r) => setTimeout(r, 500));
        continue;
      }
      if (data.status === "error") {
        showError(data.error_kind, data.error_message, pickedFile?.name);
        return;
      }
      if (data.status === "ready") {
        updateRunning({ ...data, stage: 5, progress: 1 });
        const track = data.tracks[data.active_track];
        layerPack = track.layers;
        fillBand(track.summary);
        fillDownloads(track.downloads);
        await preloadTrack(track);
        body.dataset.state = "done";
        mode();
        layout();
        handle.focus({ preventScroll: true });
        return;
      }
      await new Promise((r) => setTimeout(r, 400));
    }
  }

  let runTimer = null;
  function startRunClock() {
    const t0 = Date.now();
    if (runTimer) clearInterval(runTimer);
    runTimer = setInterval(() => {
      if (body.dataset.state !== "running") {
        clearInterval(runTimer);
        runTimer = null;
        return;
      }
      $(".run-num").textContent = formatElapsed(Math.floor((Date.now() - t0) / 1000));
    }, 250);
  }

  async function startRun() {
    if (!config?.model_ready) {
      showError("model_missing");
      return;
    }
    if (body.dataset.source === "file" && !pickedFile) {
      showError("bad_file", null, "your file");
      return;
    }
    if (body.dataset.source === "sample" && !config?.has_sample_data) {
      showError("no_data", "Sand Creek sample files are missing from the l1b folder.");
      return;
    }
    openOwn(false, true);
    body.dataset.state = "running";
    layout();
    $(".running").setAttribute("tabindex", "-1");
    $(".running").focus();
    setProgress(0);
    startRunClock();

    const fd = new FormData();
    fd.append("data_source", body.dataset.source);
    const trackSel = $("#trackSel");
    const val = trackSel?.value || "";
    fd.append("sand_track", val.includes("All") ? "all" : "01");
    if (body.dataset.source === "file" && pickedFile) fd.append("uploads", pickedFile);

    let res;
    try {
      res = await fetch("/api/jobs", { method: "POST", body: fd });
    } catch {
      showError("bad_file");
      return;
    }
    if (!res.ok) {
      let detail = {};
      try {
        detail = await res.json();
      } catch {
        /* noop */
      }
      const d = detail.detail || detail;
      showError(d.kind || "bad_file", d.message, pickedFile?.name);
      return;
    }
    const { job_id: jobId } = await res.json();
    await pollJob(jobId);
  }

  document.querySelectorAll(".cta-run, #ownRun").forEach((b) => b.addEventListener("click", () => startRun()));

  $("#errFilePick").addEventListener("click", () => {
    body.dataset.source = "file";
    openOwn(true);
    fileInput.click();
  });
  $("#errFileSample").addEventListener("click", () => {
    body.dataset.source = "sample";
    pickedFile = null;
    fileInput.value = "";
    syncSourceUi();
    body.dataset.state = "idle";
    layout();
  });
  $("#errModelCheck").addEventListener("click", async () => {
    const res = await fetch("/api/config");
    config = await res.json();
    if (config.model_ready) {
      body.dataset.state = "idle";
      layout();
    }
  });
  $("#errModelHelp").addEventListener("click", () => {
    const cmd = config?.model_setup_command || "python3 code/selflearn.py";
    window.alert(
      `One-time setup (about 20 minutes on this computer):\n\nOpen a terminal in this project folder and run:\n\n${cmd}\n\nThen press Check again here.`
    );
  });

  async function init() {
    const res = await fetch("/api/config");
    config = await res.json();
    const trackSel = $("#trackSel");
    if (trackSel && config.sand_creek_tracks?.length) {
      trackSel.innerHTML = "";
      const o1 = document.createElement("option");
      o1.textContent = "Track 01 — about 1–2 minutes";
      o1.value = "01";
      trackSel.appendChild(o1);
      if (config.sand_creek_tracks.length > 1) {
        const oa = document.createElement("option");
        oa.textContent = "All 19 tracks — about 10 minutes";
        oa.value = "all";
        trackSel.appendChild(oa);
      }
    }
    syncSourceUi();
    applyLayers();
    mode();
    setSplit(vert ? 30 : 50);
    layout();
    if (!config.model_ready && !q.get("state")) {
      /* stay idle until user runs */
    }
  }

  applyLayers();
  const relayout = () => {
    mode();
    layout();
  };
  addEventListener("resize", relayout);
  imgs[0].addEventListener("load", layout);
  document.fonts.ready.then(layout);
  init();
})();