#!/usr/bin/env python3
"""Static viewer + figures for the PROVISIONAL four-layer map (LAND / FIRE / SMOKE / CLOUD), track by track. Every number shown is computed here.
Display PNGs are downsampled to <=2000 px wide. Per output pixel: FIRE if any fire pixel in the block (so fire stays visible), other layers if
>=50% of the block's valid pixels. Full resolution is in layers4/tracks/*/<stem>.<LAYER>.tif."""
import glob, os, json, datetime as dt, numpy as np
from osgeo import gdal; gdal.UseExceptions()
from PIL import Image, ImageDraw, ImageFont
R = '/workspace/master-fire'; V = f'{R}/vast_run_26-681-00'; L = f'{V}/layers4'; VW = f'{V}/viewer'; FG = f'{V}/figures'
os.makedirs(f'{VW}/img', exist_ok=True)
COL = {'LAND': (200, 160, 96), 'FIRE': (255, 32, 0), 'SMOKE': (150, 156, 168), 'CLOUD': (0, 200, 255)}
BURN = (110, 60, 20)
ALPHA = {'LAND': 150, 'FIRE': 255, 'SMOKE': 170, 'CLOUD': 200}
FONTS = glob.glob('/usr/share/fonts/**/DejaVuSans*.ttf', recursive=True) + glob.glob(f'{R}/env/.pixi/envs/default/**/DejaVuSans*.ttf', recursive=True)
def font(sz, bold=False):
    c = [p for p in FONTS if p.endswith('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]; return ImageFont.truetype((c or FONTS)[0], sz)
def rd(p):
    d = gdal.Open(p); a = d.ReadAsArray(); d = None; return a
def pt_label(s):
    p = s.split('_'); t0 = dt.datetime.strptime(p[3] + p[4], '%Y%m%d%H%M'); t1 = dt.datetime.strptime(p[3] + p[5], '%Y%m%d%H%M')
    if t1 < t0: t1 += dt.timedelta(days=1)
    f = lambda t: (t - dt.timedelta(hours=7)).strftime('%-I:%M %p'); return f'{f(t0)}–{f(t1)} PT, Aug 11'
stems = sorted(os.path.basename(d.rstrip('/')) for d in glob.glob(f'{L}/tracks/*/')); stems = [s for s in stems if '2669100' not in s]; assert len(stems) == 19
counts = json.load(open(f'{L}/class4_pixel_counts.json'))
# global stretch (same as figures): SWIR false colour B22/B9/B5
samp = {i: [] for i in (2, 3, 4)}
for s in stems:
    b = rd(f'{R}/bg_26-681-00/{s}.bg6.tif')[:, ::7, ::7]
    for i in samp: samp[i].append(b[i][b[i] != -9999])
LO = {i: np.percentile(np.concatenate(samp[i]), 2) for i in samp}; HI = {i: np.percentile(np.concatenate(samp[i]), 99) for i in samp}
def blocks(n, m): e = (np.arange(m + 1) * n / m).astype(int); return e[:-1], e
def reduce(mask, ye, xe):
    return np.add.reduceat(np.add.reduceat(mask.astype(np.float32), ye, 0), xe, 1)
meta = []; thumbs = {}
for s in stems:
    t = s.split('_')[2]; c = rd(f'{L}/tracks/{s}/{s}.class4.tif'); b = rd(f'{R}/bg_26-681-00/{s}.bg6.tif')
    H, W = c.shape; Wd = min(2000, W); Hd = max(1, int(round(H * Wd / W)))
    ys, _ = blocks(H, Hd); xs, _ = blocks(W, Wd)
    yi = (np.arange(Hd) * H / Hd).astype(int); xi = (np.arange(Wd) * W / Wd).astype(int)
    bg = np.zeros((Hd, Wd, 3), np.float32)
    for k, i in enumerate((4, 3, 2)): bg[..., k] = np.clip((b[i][yi][:, xi] - LO[i]) / (HI[i] - LO[i]), 0, 1) ** 0.8
    nod = b[0][yi][:, xi] == -9999; bg[nod] = 1
    v = c != 255; nv = np.maximum(reduce(v, ys, xs), 1)
    lay = {n: reduce(c // 10 == k, ys, xs) for k, n in [(1, 'LAND'), (2, 'FIRE'), (3, 'SMOKE'), (4, 'CLOUD')]}
    burn = reduce(c == 11, ys, xs)
    disp = {'FIRE': lay['FIRE'] > 0}
    for n in ('LAND', 'SMOKE', 'CLOUD'): disp[n] = (lay[n] / nv) >= 0.5
    burnd = disp['LAND'] & (burn / nv >= 0.25)
    base = f'{VW}/img/t{t}'
    Image.fromarray((bg * 255).astype(np.uint8)).save(f'{base}_bg.jpg', quality=85)
    comb = np.zeros((Hd, Wd, 4), np.uint8)
    for n in ('LAND', 'SMOKE', 'CLOUD', 'FIRE'):   # paint order = priority (fire on top)
        a = np.zeros((Hd, Wd, 4), np.uint8); a[disp[n]] = COL[n] + (ALPHA[n],)
        if n == 'LAND': a[burnd] = BURN + (ALPHA[n],)
        Image.fromarray(a).save(f'{base}_{n}.png', optimize=True); comb[disp[n]] = a[disp[n]]
    Image.fromarray(comb).save(f'{base}_combined.png', optimize=True)
    st = counts[t]; pct = {n: round(100 * st[n] / st['valid'], 1) for n in COL}
    meta.append({'t': t, 'label': pt_label(s), 'w': Wd, 'h': Hd, 'valid': st['valid'], 'px': {n: st[n] for n in COL}, 'pct': pct, 'burn_px': st['LAND_burnscar'], 'stem': s})
    # thumbnail composite for figures
    o = bg.copy()
    for n in ('LAND', 'SMOKE', 'CLOUD', 'FIRE'):
        al = ALPHA[n] / 255 * (0.55 if n != 'FIRE' else 1); col = np.array(COL[n]) / 255
        o[disp[n]] = o[disp[n]] * (1 - al) + col * al
        if n == 'LAND': o[burnd] = o[burnd] * (1 - al) + np.array(BURN) / 255 * al
    thumbs[t] = (bg, o, disp, burnd, nod)
    print(t, Wd, Hd, pct)
json.dump(meta, open(f'{VW}/tracks.json', 'w'), indent=1)
# ---------- HTML viewer ----------
html = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sand Creek 26-681-00 · 4 layers (provisional)</title><style>
body{font-family:system-ui,sans-serif;margin:0;padding:12px;background:#fafafa;color:#111}h1{font-size:20px;margin:4px 0}
.note{font-size:13px;color:#555;margin:4px 0 10px}.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:8px 0}
label.tg{display:inline-flex;align-items:center;gap:6px;padding:6px 10px;border:1px solid #ccc;border-radius:18px;background:#fff;font-size:15px;cursor:pointer}
.sw{width:16px;height:16px;border-radius:3px;border:1px solid #333;display:inline-block}#stage{position:relative;width:100%;overflow:auto;border:1px solid #ccc;background:#fff}
#stage img{position:absolute;left:0;top:0;width:100%;image-rendering:pixelated}#stats{font-size:14px;margin:6px 0}select,input{font-size:15px}
</style></head><body>
<h1>Sand Creek fire · MASTER 26-681-00 · LAND / FIRE / SMOKE / CLOUD</h1>
<div class="note"><b>Provisional v0</b>: one class per SIT-FUSE cluster. FIRE comes from the upstream fire list; CLOUD and SMOKE come from my spectral rules on cluster means. Burn scar is shown inside LAND (darker brown). Not checked by an expert yet; Phase 3 replaces this.</div>
<div class="bar"><label>Track <select id="trk"></select></label>
<label class="tg"><input type="checkbox" id="cb_combined"> Combined overlay</label></div>
<div class="bar" id="toggles"></div>
<div class="bar"><label>Layer opacity <input type="range" id="op" min="0" max="100" value="85"></label></div>
<div id="stats"></div><div id="stage"></div>
<div class="note">Background: SWIR false colour (2.21 / 0.87 / 0.65 µm); active fire glows red-orange. White = no data. Display downsampled to ≤2000 px wide (fire shown if any fire pixel in the block; other layers if ≥50% of the block). Full-resolution GeoTIFF masks: layers4/tracks/&lt;track&gt;/&lt;stem&gt;.LAND|FIRE|SMOKE|CLOUD.tif and .class4.tif.</div>
<script>
const COL=__COL__, T=__META__, L=["LAND","FIRE","SMOKE","CLOUD"];
const sel=document.getElementById('trk'), st=document.getElementById('stage'), tg=document.getElementById('toggles');
T.forEach((m,i)=>{const o=document.createElement('option');o.value=i;o.text='Track '+m.t+' · '+m.label;sel.appendChild(o)});
L.forEach(n=>{const l=document.createElement('label');l.className='tg';l.innerHTML=`<input type="checkbox" id="cb_${n}" ${n=='LAND'?'':'checked'}><span class="sw" style="background:rgb(${COL[n]})"></span>${n} <span id="pc_${n}"></span>`;tg.appendChild(l)});
function draw(){const m=T[sel.value];st.innerHTML='';st.style.paddingTop=(100*m.h/m.w)+'%';
 const add=(src,id)=>{const im=document.createElement('img');im.src=src;if(id)im.id=id;st.appendChild(im)};
 add('img/t'+m.t+'_bg.jpg');add('img/t'+m.t+'_combined.png','im_combined');L.forEach(n=>add('img/t'+m.t+'_'+n+'.png','im_'+n));
 L.forEach(n=>document.getElementById('pc_'+n).textContent=m.pct[n]+'%');
 document.getElementById('stats').textContent=`Valid pixels ${m.valid.toLocaleString()} · FIRE ${m.px.FIRE.toLocaleString()} px · burn scar (in LAND) ${m.burn_px.toLocaleString()} px`;vis()}
function vis(){const op=document.getElementById('op').value/100, comb=document.getElementById('cb_combined').checked;
 document.getElementById('im_combined').style.display=comb?'block':'none';document.getElementById('im_combined').style.opacity=op;
 L.forEach(n=>{const e=document.getElementById('im_'+n);e.style.display=(!comb&&document.getElementById('cb_'+n).checked)?'block':'none';e.style.opacity=op})}
sel.onchange=draw;document.getElementById('op').oninput=vis;document.getElementById('cb_combined').onchange=vis;L.forEach(n=>document.getElementById('cb_'+n).onchange=vis);
sel.value=T.findIndex(m=>m.t=='11');draw();
</script></body></html>'''
html = html.replace('__COL__', json.dumps({k: ','.join(map(str, v)) for k, v in COL.items()})).replace('__META__', json.dumps(meta))
open(f'{VW}/index.html', 'w').write(html)
# ---------- figures ----------
def save(img, name):
    p = f'{FG}/{name}'; img.save(p, optimize=True)
    if os.path.getsize(p) > 1.9e6: img.convert('RGB').quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(p, optimize=True)
    print(name, img.size, os.path.getsize(p))
def legend(d, x, y, sz=22):
    for n in ('LAND', 'FIRE', 'SMOKE', 'CLOUD'):
        d.rectangle([x, y + 3, x + 22, y + 25], fill=COL[n], outline='black'); d.text((x + 30, y), n, font=font(sz, True), fill='black'); x += 140
    d.rectangle([x, y + 3, x + 22, y + 25], fill=BURN, outline='black'); d.text((x + 30, y), 'burn scar (part of LAND)', font=font(sz), fill='black')
def toimg(a, w):
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)); return im.resize((w, max(1, int(im.size[1] * w / im.size[0]))), Image.NEAREST)
# (a) track 11: background, 4 separate layers, combined
t = '11'; bg, o, disp, burnd, nod = thumbs[t]; m = [x for x in meta if x['t'] == t][0]; Wf = 1500
panels = [('SWIR false colour (what the scene looks like)', bg)]
for n in ('LAND', 'FIRE', 'SMOKE', 'CLOUD'):
    a = np.ones_like(bg) * 0.82; a[disp[n]] = np.array(COL[n]) / 255
    if n == 'LAND': a[burnd] = np.array(BURN) / 255
    a[nod] = 1
    lab = f'{n}: {m["pct"][n]}% of valid pixels' + (f' ({m["px"]["FIRE"]:,} px)' if n == 'FIRE' else '') + (f' · burn scar {m["burn_px"]:,} px' if n == 'LAND' else '')
    panels.append((lab, a))
panels.append(('Combined overlay', o))
ims = [(lab, toimg(a, Wf)) for lab, a in panels]; ph = ims[0][1].size[1]
can = Image.new('RGB', (Wf + 40, 150 + len(ims) * (ph + 48) + 20), 'white'); d = ImageDraw.Draw(can)
d.text((20, 12), f'Track {t} ({m["label"]}): four separate layers', font=font(30, True), fill='black')
d.text((20, 56), 'Provisional v0: one class per cluster, rules not yet checked by an expert. FIRE = upstream fire list; CLOUD/SMOKE = my spectral rules.', font=font(19), fill=(80, 80, 80))
legend(d, 20, 92); d.text((900, 94), 'light gray = not in layer, white = no data', font=font(18), fill=(80, 80, 80)); yy = 150
for lab, im in ims:
    d.text((20, yy), lab, font=font(22, True), fill='black'); can.paste(im, (20, yy + 32)); yy += ph + 48
save(can, 'layers4_track11.png')
# (b) all-tracks combined contact sheet (phone: single column)
Wd = 1080; F = font(22); rows = []
for x in meta:
    rows.append((x, toimg(thumbs[x['t']][1], Wd)))
H = 150 + sum(im.size[1] + 54 for _, im in rows) + 20; can = Image.new('RGB', (Wd + 40, H), 'white'); d = ImageDraw.Draw(can)
d.text((20, 12), 'All 19 tracks: LAND / FIRE / SMOKE / CLOUD (provisional v0)', font=font(28, True), fill='black')
d.text((20, 52), 'Each strip is scaled to the page width. Fire is shown if any fire pixel is in the block. White = no data.', font=font(19), fill=(80, 80, 80))
legend(d, 20, 92, 20); yy = 150
for x, im in rows:
    d.text((20, yy + 8), f'Track {x["t"]}', font=font(24, True), fill='black')
    p = x['pct']; d.text((160, yy + 11), f'{x["label"]} · fire {x["px"]["FIRE"]:,} px · smoke {p["SMOKE"]}% · cloud {p["CLOUD"]}% · land {p["LAND"]}%', font=font(18), fill=(60, 60, 60))
    can.paste(im, (20, yy + 44)); yy += im.size[1] + 54
save(can, 'layers4_overview.png')
