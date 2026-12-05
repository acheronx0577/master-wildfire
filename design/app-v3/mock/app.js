/* Mock driver. URL: ?state=idle|running|done|error-file|error-model &source=sample|file &zoom=N &menu=download &panel=data */
(() => {
  const q = new URLSearchParams(location.search);
  const body = document.body, root = document.documentElement;
  const $ = s => document.querySelector(s);
  const stage = $('.stage'), tracks = [...document.querySelectorAll('.track')];
  const handle = $('.handle');
  const layers = [...document.querySelectorAll('.layer')], imgs = [...document.querySelectorAll('.img-layer')];
  const NAMES = { true: 'True colour', ir: 'Infrared', heat: 'Heat', labels: 'Labels' };
  let L = q.get('left') || 'true', R = q.get('right') || 'labels', view = q.get('view') === 'grid' ? 'grid' : 'compare', picking = null;
  const M_PX = 34.52;                 // metres per map pixel (north-up grid built from the file's own lat/lon)
  const FIRE = { x: 0.36, y: 0.62 };  // where the fire front sits on the map (fraction), from the class raster
  let vert = false, wide = true, zoom = 1, cx = 0.5, cy = 0.5, s = 1, MW = 3080, MH = 1180;

  body.dataset.state = q.get('state') || 'idle';
  body.dataset.source = q.get('source') || 'sample';
  if (q.has('zoom')) zoom = +q.get('zoom');
  if (q.has('nomotion')) body.classList.add('nomotion');

  function mode() {
    wide = innerWidth >= 1000 && innerHeight >= 620;
    vert = !wide && innerWidth < innerHeight;
    body.classList.toggle('wide', wide); body.classList.toggle('compact', !wide);
    [MW, MH] = vert ? [1180, 3080] : [3080, 1180];
    imgs.forEach(im => { const k = im.dataset.src, ext = k === 'classes' ? 'png' : 'webp', src = `img/map-${k}${vert ? '-v' : ''}.${ext}`; if (!im.src.endsWith(src)) im.src = src; });
    tracks.forEach(t => { t.style.width = MW + 'px'; t.style.height = MH + 'px'; });
    root.style.setProperty('--north', vert ? '90deg' : '0deg');
    $('.north').setAttribute('aria-label', vert ? 'North is to the right' : 'North is up');
    $('.flight').textContent = vert ? 'Flew top → bottom (west → east)' : 'Flew west → east';
    if (!wide) root.style.setProperty('--dock-h', $('.dock').offsetHeight + 'px');
    body.classList.toggle('grid', view === 'grid');
  }

  function layout() {
    const st = body.dataset.state, done = st === 'done';
    if (!wide) {
      // compact: stage height follows content; done = whole track at fit-width (page scroll reaches all of it)
      const g = done && view === 'grid' ? 2 : 1;
      const sh = done ? Math.round((innerWidth / g) * MH / MW) * g + (g - 1) * 4 : Math.round(innerHeight * (st === 'idle' ? 0.5 : 0.34));
      root.style.setProperty('--stage-h', sh + 'px');
    }
    root.style.setProperty('--band-h', $('.band').offsetHeight + 'px');
    const grid = done && view === 'grid';
    let sw = stage.clientWidth;
    let sh = wide ? (done ? innerHeight - $('.band').offsetHeight : innerHeight) : parseFloat(getComputedStyle(root).getPropertyValue('--stage-h'));
    if (grid) {   // every tile gets the same viewport (linked zoom + pan)
      const gt = wide ? $('.nav').offsetHeight : 0, avail = wide ? sh - gt - 64 : sh;
      sw = (sw - 4) / 2; sh = (avail - 4) / 2;
      root.style.setProperty('--gt', gt + 'px'); root.style.setProperty('--tw', sw + 'px'); root.style.setProperty('--th', sh + 'px');
    }
    let x, y;
    if (done) {
      const fit = Math.min(sw / MW, sh / MH);
      s = fit * zoom;
      const fx = vert ? 1 - FIRE.y : FIRE.x, fy = vert ? FIRE.x : FIRE.y;
      if (grid && wide) root.style.setProperty('--mapbar-h', '64px');
      if (zoom > 1) { cx = cx === 0.5 ? fx : cx; cy = cy === 0.5 ? fy : cy; }
      x = sw / 2 - cx * MW * s; y = sh / 2 - cy * MH * s;
      if (MW * s > sw) x = Math.min(0, Math.max(sw - MW * s, x)); else x = (sw - MW * s) / 2;
      if (MH * s > sh) y = Math.min(0, Math.max(sh - MH * s, y)); else y = (sh - MH * s) / 2;
      // where the picture sits (for divider + map frame row)
      const top = Math.max(0, y), h = Math.min(sh, y + MH * s) - top;
      root.style.setProperty('--img-top', top + 'px'); root.style.setProperty('--img-h', h + 'px');
      if (!grid) root.style.setProperty('--mapbar-h', Math.max(56, sh - (top + h)) + 'px');
      root.style.setProperty('--handle-y', vert ? Math.min(innerHeight * 0.42, top + h / 2) + 'px' : (top + h / 2) + 'px');
      root.style.setProperty('--km10', (10000 / M_PX * s).toFixed(1) + 'px');
      $('.zlabel').textContent = zoom === 1 ? 'Whole track' : Math.round(zoom * 100) + '%';
      body.classList.toggle('zoomed', zoom > 1);
      miniBox(x, y, sw, sh);
    } else {
      // idle / running / errors: cover the screen, centred on the fire + rising column
      s = Math.max(sw / MW, sh / MH) * 1.18;
      const fx = vert ? 0.5 : 0.42, fy = vert ? 0.40 : 0.5;
      x = Math.min(0, Math.max(sw - MW * s, sw / 2 - fx * MW * s));
      y = Math.min(0, Math.max(sh - MH * s, sh / 2 - fy * MH * s));
    }
    tracks.forEach(t => { t.style.transform = `translate3d(${x}px,${y}px,0) scale(${s})`; });
  }

  function miniBox(x, y, sw, sh) {
    const img = $('.img-mini'), b = $('.minimap-box'); const k = img.clientWidth / MW;
    b.style.left = (img.offsetLeft + Math.max(0, -x / s) * k) + 'px';
    b.style.top = (img.offsetTop + Math.max(0, -y / s) * k) + 'px';
    b.style.width = Math.min(MW, sw / s) * k + 'px'; b.style.height = Math.min(MH, sh / s) * k + 'px';
  }

  function setSplit(p) {
    p = Math.max(0, Math.min(100, p));
    root.style.setProperty('--split', p);
    handle.setAttribute('aria-valuenow', Math.round(p));
    handle.setAttribute('aria-valuetext', `${Math.round(p)}% ${NAMES[L]}, ${100 - Math.round(p)}% ${NAMES[R]}`);
  }

  // Divider: drag ONLY from the handle (stage keeps touch-action: pan-y on phones)
  let drag = false;
  handle.addEventListener('pointerdown', e => { drag = true; body.classList.add('dragging'); handle.setPointerCapture(e.pointerId); });
  handle.addEventListener('pointermove', e => { if (drag) { const r = stage.getBoundingClientRect(); setSplit((e.clientX - r.left) / r.width * 100); } });
  handle.addEventListener('pointerup', () => { drag = false; body.classList.remove('dragging'); });
  handle.addEventListener('keydown', e => {
    const v = +handle.getAttribute('aria-valuenow'), st = e.shiftKey ? 10 : 2;
    const k = { ArrowLeft: v - st, ArrowDown: v - st, ArrowRight: v + st, ArrowUp: v + st, Home: 0, End: 100, PageDown: v - 10, PageUp: v + 10 }[e.key];
    if (k === undefined) return; e.preventDefault(); setSplit(k);
  });

  // Zoom + pan (desktop): buttons, wheel/pinch, drag on the picture, minimap click
  const setZoom = z => { zoom = Math.max(1, Math.min(8, z)); if (zoom === 1) { cx = cy = 0.5; } layout(); };
  $('#zoomIn').addEventListener('click', () => setZoom(zoom * 2));
  $('#zoomOut').addEventListener('click', () => setZoom(zoom / 2));
  stage.addEventListener('wheel', e => { if (wide && body.dataset.state === 'done' && (e.ctrlKey || zoom > 1)) { e.preventDefault(); if (e.ctrlKey) setZoom(zoom * (e.deltaY < 0 ? 1.25 : 0.8)); else { cx += e.deltaX / (MW * s); cy += e.deltaY / (MH * s); layout(); } } }, { passive: false });
  $('.minimap-strip').addEventListener('click', e => { const r = $('.img-mini').getBoundingClientRect(); cx = (e.clientX - r.left) / r.width; cy = (e.clientY - r.top) / r.height; layout(); });
  $('.minimap-strip').addEventListener('keydown', e => { const d = { ArrowLeft: [-.05, 0], ArrowRight: [.05, 0], ArrowUp: [0, -.05], ArrowDown: [0, .05] }[e.key]; if (d) { e.preventDefault(); cx += d[0]; cy += d[1]; layout(); } });

  // Run (mock timeline; the real app moves on only when the result images have loaded)
  document.querySelectorAll('.cta-run, #ownRun').forEach(b => b.addEventListener('click', () => {
    openOwn(false, true); body.dataset.state = 'running'; layout(); $('.running').setAttribute('tabindex', '-1'); $('.running').focus();
    setTimeout(() => { body.dataset.state = 'done'; layout(); handle.focus({ preventScroll: true }); }, 2400);
  }));

  // Download menu (one button, formats inside)
  const menu = $('#dlMenu');
  function toggleDl(open, opener) {
    body.classList.toggle('dl-open', open); menu.inert = !open;
    ['#dlBtn', '#dlBtn2'].forEach(id => $(id).setAttribute('aria-expanded', open));
    if (open) menu.querySelector('a').focus(); else (opener || $(wide ? '#dlBtn' : '#dlBtn2')).focus();
  }
  menu.inert = true;
  document.addEventListener('pointerdown', e => { if (picking && !e.target.closest('.viewbar')) openPicker(null); });
  ['#dlBtn', '#dlBtn2'].forEach(id => $(id).addEventListener('click', e => toggleDl(!body.classList.contains('dl-open'), e.currentTarget)));
  menu.addEventListener('keydown', e => { if (e.key === 'Escape') toggleDl(false); });

  // "Use your own data" dialog: focus in, trap Tab, return focus; picking a file switches the source visibly
  const own = $('#ownData'), ownBtn = $('#ownDataBtn');
  function openOwn(v, silent) {
    own.classList.toggle('open', v); own.inert = !v;
    ['main', '.nav', '.dock'].forEach(s => $(s).inert = v);
    if (v) own.querySelector(body.dataset.source === 'file' ? '.opt-file' : '.opt-sample').focus();
    else if (!silent) ownBtn.focus();
  }
  function syncRadios() { own.querySelectorAll('[role=radio]').forEach(r => r.setAttribute('aria-checked', r.classList.contains(body.dataset.source === 'file' ? 'opt-file' : 'opt-sample'))); }
  ownBtn.addEventListener('click', () => openOwn(true));
  $('#ownClose').addEventListener('click', () => openOwn(false));
  own.querySelector('.opt-sample').addEventListener('click', () => { body.dataset.source = 'sample'; syncRadios(); });
  own.querySelector('.opt-file').addEventListener('click', () => { body.dataset.source = 'file'; syncRadios(); /* real app: opens the file picker; source flips only after a file is chosen */ });
  own.addEventListener('keydown', e => {
    if (e.key === 'Escape') openOwn(false);
    if (e.key !== 'Tab') return;
    const f = [...own.querySelectorAll('button,select,summary')].filter(el => el.offsetParent); const i = f.indexOf(document.activeElement);
    if (e.shiftKey && i <= 0) { f[f.length - 1].focus(); e.preventDefault(); } else if (!e.shiftKey && i === f.length - 1) { f[0].focus(); e.preventDefault(); }
  });
  syncRadios();

  // Layers: pick what each side shows (Air compare pickers + Apple Maps thumbnails), or see all four
  function applyLayers() {
    layers.forEach(el => { el.classList.toggle('is-left', el.dataset.layer === L); el.classList.toggle('is-right', el.dataset.layer === R); });
    $('#pickL .vname').textContent = NAMES[L]; $('#pickR .vname').textContent = NAMES[R];
    $('.h-left').textContent = NAMES[L]; $('.h-right').textContent = NAMES[R];
    $('#stage').setAttribute('aria-label', view === 'grid' ? 'Sand Creek, Track 01: all four pictures, north up' : `Sand Creek, Track 01: ${NAMES[L]} on the left, ${NAMES[R]} on the right, north up`);
    document.querySelectorAll('.vm').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === view));
    body.classList.toggle('grid', view === 'grid');
  }
  const lm = $('#layerMenu'); lm.inert = true;
  function openPicker(side, opener) {
    picking = side; const open = !!side;
    body.classList.toggle('lm-open', open); lm.inert = !open;
    ['#pickL', '#pickR'].forEach(id => $(id).setAttribute('aria-expanded', open && ((side === 'L') === (id === '#pickL'))));
    if (!open) { if (opener) opener.focus(); return; }
    $('#layerMenuTitle').textContent = side === 'L' ? 'Left side shows' : 'Right side shows';
    const cur = side === 'L' ? L : R, other = side === 'L' ? R : L;
    lm.querySelectorAll('.lopt').forEach(b => { b.setAttribute('aria-checked', b.dataset.layer === cur); b.setAttribute('aria-disabled', b.dataset.layer === other); });
    if (wide) { const vb = $('.viewbar').getBoundingClientRect(), br = $(side === 'L' ? '#pickL' : '#pickR').getBoundingClientRect(); root.style.setProperty('--lm-x', Math.min(br.left - vb.left, innerWidth - vb.left - lm.offsetWidth - 16) + 'px'); }
    lm.querySelector('.lopt[aria-checked=true]').focus();
  }
  $('#pickL').addEventListener('click', e => openPicker(picking === 'L' ? null : 'L', e.currentTarget));
  $('#pickR').addEventListener('click', e => openPicker(picking === 'R' ? null : 'R', e.currentTarget));
  lm.addEventListener('click', e => {
    const b = e.target.closest('.lopt'); if (!b || b.getAttribute('aria-disabled') === 'true') return;
    const opener = $(picking === 'L' ? '#pickL' : '#pickR');
    body.classList.add('swap'); if (picking === 'L') L = b.dataset.layer; else R = b.dataset.layer; applyLayers();
    requestAnimationFrame(() => body.classList.remove('swap')); openPicker(null, opener);
  });
  lm.addEventListener('keydown', e => {
    const items = [...lm.querySelectorAll('.lopt')], i = items.indexOf(document.activeElement);
    if (e.key === 'Escape') { e.preventDefault(); openPicker(null, $(picking === 'L' ? '#pickL' : '#pickR')); }
    else if (e.key === 'ArrowDown') { e.preventDefault(); items[(i + 1) % items.length].focus(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); items[(i + items.length - 1) % items.length].focus(); }
    else if (e.key === 'Home') { e.preventDefault(); items[0].focus(); } else if (e.key === 'End') { e.preventDefault(); items[items.length - 1].focus(); }
    else if (e.key === 'Tab') openPicker(null);
  });
  document.querySelectorAll('.vm').forEach(b => b.addEventListener('click', () => { view = b.dataset.mode; openPicker(null); applyLayers(); mode(); layout(); }));
  // number keys 1–4 swap the right side (Midjourney-style quick keys), G toggles all four
  addEventListener('keydown', e => {
    if (body.dataset.state !== 'done' || e.target.closest('input,select,textarea,.own') || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = { '1': 'true', '2': 'ir', '3': 'heat', '4': 'labels' }[e.key];
    if (k && k !== L) { R = k; applyLayers(); }
    if (e.key === 'g' || e.key === 'G') { view = view === 'grid' ? 'compare' : 'grid'; applyLayers(); mode(); layout(); }
  });
  applyLayers();

  mode();
  setSplit(q.has('split') ? +q.get('split') : (vert ? 30 : 30));
  const relayout = () => { mode(); layout(); };
  addEventListener('resize', relayout);
  imgs[0].addEventListener('load', layout);
  document.fonts.ready.then(layout);
  layout();
  if (q.get('menu') === 'download') toggleDl(true);
  if (q.get('menu') === 'layers') setTimeout(() => openPicker('R'), 50);
  if (q.get('panel') === 'data') openOwn(true);
  if (q.has('p')) root.style.setProperty('--p', q.get('p'));
})();
