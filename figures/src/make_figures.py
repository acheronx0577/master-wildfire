#!/usr/bin/env python3
"""Figures for the Vast GPU run of MASTER 26-681-00. All numbers are computed here from the data files.
Inputs: vast_run_26-681-00/runs/tracks/*/ (GPU heir_id), bg_26-681-00/*.bg6.tif (box-CPU-warped bands on the same grid),
upstream FIREX mapping yaml, parity rasters. Never reads 26-691-00."""
import glob, os, json, datetime as dt, numpy as np, yaml
from osgeo import gdal; gdal.UseExceptions()
from PIL import Image, ImageDraw, ImageFont
R = '/workspace/master-fire'; V = f'{R}/vast_run_26-681-00'; OUT = f'{V}/figures'; BG = f'{R}/bg_26-681-00'
MAP = f'{R}/upstream/SIT_FUSE_e961d28_bncompat/src/sit_fuse/config/postprocess/geotiff_gen/fire/master_geotiff_gen_precise_annotation_firex.yaml'
y = yaml.safe_load(open(MAP)); CL = {n: np.round(np.asarray(c, float) * 1000).astype(np.int64) for n, c in zip(y['context']['name'], y['context']['clusters'])}
FONTP = [p for p in glob.glob('/usr/share/fonts/**/DejaVuSans*.ttf', recursive=True) + glob.glob(f'{R}/env/.pixi/envs/default/**/DejaVuSans.ttf', recursive=True)]
def font(sz, bold=False):
    c = [p for p in FONTP if p.endswith('DejaVuSans-Bold.ttf')] if bold else [p for p in FONTP if p.endswith('DejaVuSans.ttf')]
    return ImageFont.truetype((c or FONTP)[0], sz)
stems = sorted(os.path.basename(d.rstrip('/')) for d in glob.glob(f'{V}/runs/tracks/*/'))
stems = [s for s in stems if '2669100' not in s]
assert len(stems) == 19
def rd(p):
    d = gdal.Open(p); a = d.ReadAsArray(); d = None; return a
def pt_label(s):  # MASTERL1B_2668100_11_20260811_2310_2320_V01 -> PT (PDT, UTC-7 in August)
    p = s.split('_'); day = p[3]; t0 = dt.datetime.strptime(day + p[4], '%Y%m%d%H%M'); t1 = dt.datetime.strptime(day + p[5], '%Y%m%d%H%M')
    if t1 < t0: t1 += dt.timedelta(days=1)
    f = lambda t: (t - dt.timedelta(hours=7)).strftime('%-I:%M %p')
    return f'{f(t0)}–{f(t1)} PT, Aug 11'
def load(s):
    h = rd(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif').astype(np.int64); b = rd(f'{BG}/{s}.bg6.tif').astype(np.float32)
    return h, b
# global stretch for SWIR false colour (B22 2.21um, B9 0.866um, B5 0.652um) -> bg6 band idx 4,3,2 ; true colour 2,1,0
samp = {i: [] for i in range(6)}
for s in stems:
    b = rd(f'{BG}/{s}.bg6.tif')[:, ::7, ::7]
    for i in range(6):
        v = b[i][b[i] != -9999]; samp[i].append(v)
LO = {i: np.percentile(np.concatenate(samp[i]), 2) for i in range(6)}; HI = {i: np.percentile(np.concatenate(samp[i]), 99) for i in range(6)}
def rgb(b, idx=(4, 3, 2)):
    out = np.zeros(b.shape[1:] + (3,), np.float32)
    for k, i in enumerate(idx): out[..., k] = np.clip((b[i] - LO[i]) / (HI[i] - LO[i]), 0, 1) ** 0.8
    out[b[0] == -9999] = 1.0  # outside swath: white
    return out
def to_img(a): return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
def save(img, name):
    p = f'{OUT}/{name}'; img.save(p, optimize=True)
    if os.path.getsize(p) > 1.9e6:
        img.convert('RGB').quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(p, optimize=True)
    print(name, img.size, os.path.getsize(p)); return p
stats = {}
# ---------- 1. overview ----------
Wd = 1080; rows = []
FIRE = np.array([1.0, 0.0, 0.0]); SMOKE_A = 0.30
for s in stems:
    h, b = load(s); v = h >= 0; fire = np.isin(h, CL['fire']); smoke = np.isin(h, CL['smoke'])
    t = s.split('_')[2]; stats[t] = {'valid': int(v.sum()), 'fire': int(fire.sum()), 'smoke': int(smoke.sum()), 'smoke_pct': 100 * smoke.sum() / v.sum(),
                                    'n_clusters': int(len(np.unique(h[v]))), 'label': pt_label(s), 'W': h.shape[1], 'H': h.shape[0]}
    f = h.shape[1] / Wd; nh = max(1, int(round(h.shape[0] / f)))
    yi = (np.arange(nh) * h.shape[0] / nh).astype(int); xi = (np.arange(Wd) * h.shape[1] / Wd).astype(int)
    base = rgb(b[:, yi][:, :, xi])
    # smoke fraction per output cell (block mean), fire = any fire in block (so small fires stay visible)
    ye = np.r_[yi, h.shape[0]]; xe = np.r_[xi, h.shape[1]]
    sm = np.add.reduceat(np.add.reduceat(smoke.astype(np.float32), ye[:-1], 0), xe[:-1], 1)
    cnt = np.add.reduceat(np.add.reduceat(np.ones_like(smoke, np.float32), ye[:-1], 0), xe[:-1], 1)
    fi = np.add.reduceat(np.add.reduceat(fire.astype(np.float32), ye[:-1], 0), xe[:-1], 1) > 0
    a = SMOKE_A * (sm / cnt)[..., None]; img = base * (1 - a) + 0.55 * a
    img[fi] = FIRE
    rows.append((t, s, to_img(img)))
F1, F2, F3 = font(30, True), font(22), font(24, True)
head = 190; gap = 54
H = head + sum(r[2].size[1] + gap for r in rows) + 20
can = Image.new('RGB', (Wd + 40, H), 'white'); d = ImageDraw.Draw(can)
d.text((20, 14), 'Sand Creek fire · MASTER flight 26-681-00 · all 19 tracks', font=F1, fill='black')
d.text((20, 56), 'Background: SWIR false colour (2.21 / 0.87 / 0.65 µm): hot ground glows red/orange', font=F2, fill='black')
d.text((20, 86), 'RED = pixels the upstream mapping calls fire (any in the block, so they are enlarged)', font=F2, fill=(200, 0, 0))
d.text((20, 116), 'Gray tint = upstream “smoke”: it covers 98–100% of every track (see smoke_problem.png)', font=F2, fill=(90, 90, 90))
d.text((20, 146), 'Each strip is scaled to the page width; tracks 12–19 are shorter, so they are enlarged ~1.8×. White = no data', font=F2, fill=(90, 90, 90))
yy = head
for t, s, im in rows:
    st = stats[t]
    d.text((20, yy + 8), f'Track {t}', font=F3, fill='black')
    d.text((170, yy + 11), f'{st["label"]}  ·  fire {st["fire"]:,} px  ·  smoke {st["smoke_pct"]:.1f}%', font=F2, fill=(60, 60, 60))
    can.paste(im, (20, yy + gap - 10)); yy += im.size[1] + gap
save(can, 'overview.png')
json.dump(stats, open(f'{OUT}/figure_stats.json', 'w'), indent=1)
# ---------- 2. close-ups ----------
rng = np.random.default_rng(0); PAL = rng.uniform(0.15, 1.0, (8000, 3)).astype(np.float32)
def closeup(t, win=900):
    s = [x for x in stems if x.split('_')[2] == t][0]; h, b = load(s); fire = np.isin(h, CL['fire'])
    ys, xs = np.nonzero(fire)
    # window of win x win (or track height) centred on the densest fire column range
    hist = np.bincount(xs, minlength=h.shape[1]).astype(float); cs = np.convolve(hist, np.ones(win), 'valid'); x0 = int(np.argmax(cs))
    Hh = min(win, h.shape[0]); y0 = int(np.clip(np.median(ys) - Hh / 2, 0, h.shape[0] - Hh))
    sl = (slice(y0, y0 + Hh), slice(x0, x0 + win)); hh = h[sl]; bb = b[:, sl[0], sl[1]]; v = hh >= 0
    A = rgb(bb)
    ids = np.unique(hh[v]); lut = {u: i for i, u in enumerate(ids)}
    Bm = np.ones(hh.shape + (3,), np.float32); idx = np.vectorize(lambda u: lut.get(u, 0))(hh)
    Bm[v] = PAL[idx[v] % len(PAL)]
    fz = np.isin(hh, CL['fire']); sz = np.isin(hh, CL['smoke']); bz = np.isin(hh, CL['burnscar'])
    Cm = A * 0.55 + 0.45 * 0.55; Cm[~v] = 1
    Cm[sz & v] = A[sz & v] * 0.6 + 0.4 * 0.75
    Cm[bz] = [0.45, 0.25, 0.05]; Cm[fz] = [1, 0, 0]
    pw = 520; sc = pw / win; ph = int(round(Hh * sc))
    ims = [to_img(x).resize((pw, ph), Image.NEAREST) for x in (A, Bm, Cm)]
    top = 150; bot = 150; W = 3 * pw + 4 * 20; can = Image.new('RGB', (W, top + ph + bot), 'white'); d = ImageDraw.Draw(can)
    st = stats[t]
    d.text((20, 12), f'Track {t} close-up · {st["label"]}', font=font(30, True), fill='black')
    d.text((20, 54), f'Zoom on the most fire-dense {win}×{Hh} px window (~{win*0.00027*111*0.70:.0f} km wide; whole track {st["W"]:,}×{st["H"]} px)', font=font(20), fill=(60, 60, 60))
    caps = ['1. SWIR false colour: fire glows red', f'2. Raw cluster IDs ({len(ids)} in view)', '3. Upstream mapping']
    for i, (im, c) in enumerate(zip(ims, caps)):
        x = 20 + i * (pw + 20); can.paste(im, (x, top)); d.text((x, top - 40), c, font=font(22, True), fill='black')
    yb = top + ph + 14
    d.text((20, yb), 'Panel 2: random colour per cluster, colours carry no meaning.', font=font(19), fill=(60, 60, 60))
    x3 = 20 + 2 * (pw + 20)
    for k, (col, lab) in enumerate([((255, 0, 0), f'fire {int(fz.sum()):,} px'), ((115, 64, 13), f'burn scar {int(bz.sum()):,} px'),
                                     ((191, 191, 191), f'smoke {100*sz[v].mean():.1f}% of view')]):
        d.rectangle([x3, yb + 4 + k * 30, x3 + 22, yb + 26 + k * 30], fill=col, outline='black'); d.text((x3 + 32, yb + 2 + k * 30), lab, font=font(20), fill='black')
    d.text((20, yb + 40), f'Whole track: fire {st["fire"]:,} px, {st["n_clusters"]} clusters.', font=font(19), fill=(60, 60, 60))
    d.text((20, yb + 70), 'Fire/burn scar/smoke = upstream FIREX cluster lists (not yet reviewed by an expert).', font=font(19), fill=(60, 60, 60))
    return save(can, f'closeup_track{t}.png')
fire_rank = sorted(stats, key=lambda t: -stats[t]['fire'])
for t in fire_rank[:3]: closeup(t)
# ---------- 3. smoke problem ----------
t = '11'; s = [x for x in stems if x.split('_')[2] == t][0]; h, b = load(s); v = h >= 0; sm = np.isin(h, CL['smoke'])
Wd2 = 1500; f = h.shape[1] / Wd2; nh = int(round(h.shape[0] / f)); yi = (np.arange(nh) * f).astype(int); xi = (np.arange(Wd2) * f).astype(int)
A = rgb(b[:, yi][:, :, xi]); M = np.ones((nh, Wd2, 3), np.float32); vv = v[yi][:, xi]; ss = sm[yi][:, xi]
M[vv & ss] = [0.35, 0.35, 0.35]; M[vv & ~ss] = [1.0, 0.85, 0.0]
nb = 19; barh = 360; top = 140; can = Image.new('RGB', (Wd2 + 40, top + 2 * nh + 160 + barh + 120), 'white'); d = ImageDraw.Draw(can)
d.text((20, 12), 'The problem: upstream mapping calls almost everything “smoke”', font=font(32, True), fill='black')
d.text((20, 60), f'Track {t} ({stats[t]["label"]}): {100*sm[v].mean():.1f}% of {int(v.sum()):,} valid pixels mapped smoke', font=font(24), fill=(150, 0, 0))
d.text((20, 96), 'Top: what the scene looks like (SWIR false colour). Bottom: dark gray = “smoke”, yellow = not smoke. White = no data.', font=font(20), fill=(60, 60, 60))
can.paste(to_img(A), (20, top)); can.paste(to_img(M), (20, top + nh + 20))
yb = top + 2 * nh + 50
d.text((20, yb), 'Share of each track mapped “smoke” (all 19 tracks)', font=font(24, True), fill='black')
bw = (Wd2 - 40) / nb; y0b = yb + 50; base = y0b + barh
for i, tt in enumerate(sorted(stats)):
    p = stats[tt]['smoke_pct']; x = 40 + i * bw; hgt = barh * p / 100
    d.rectangle([x + 6, base - hgt, x + bw - 6, base], fill=(90, 90, 90))
    d.text((x + 8, base - hgt - 26), f'{p:.1f}', font=font(17), fill='black'); d.text((x + bw / 2 - 12, base + 6), tt, font=font(18), fill='black')
d.line([30, base, Wd2, base], fill='black', width=2); d.line([34, y0b, 34, base], fill='black', width=2)
for q in (0, 50, 100): d.line([28, base - barh * q / 100, 34, base - barh * q / 100], fill='black', width=2); d.text((0, base - barh * q / 100 - 10), f'{q}', font=font(15), fill='black')
d.text((20, base + 40), 'Track number (bar labels = % smoke). Plain smoke-free ground is being labelled smoke, so the upstream cluster → class', font=font(19), fill=(60, 60, 60))
d.text((20, base + 66), 'table is not usable for smoke here. Phase 3 replaces it with expert-labelled spots for each cluster.', font=font(19), fill=(60, 60, 60))
save(can, 'smoke_problem.png')
# ---------- 4. parity ----------
P = f'{V}/parity_box'; g = rd(f'{P}/t11crop_gpu.heir_id.tif').astype(np.int64); c = rd(f'{P}/t11crop_instcpu.heir_id.tif').astype(np.int64)
bx = rd(glob.glob(f'{R}/runs/sandcreek_t11_crop/*79175clusters.no_geo.tif')[0]).astype(np.float64); bx = np.where(bx < 0, -1, np.round(bx * 1000)).astype(np.int64)
g2 = g[:bx.shape[0], :bx.shape[1]]; c2 = c[:bx.shape[0], :bx.shape[1]]
d1 = (g2 != c2); d2 = (g2 != bx) & (g2 >= 0) & (bx >= 0); n = int(((g2 >= 0) & (bx >= 0)).sum())
pw = 560; scl = pw / bx.shape[1]; ph = int(bx.shape[0] * scl)
def dmap(dm, ring):
    im = Image.new('RGB', (pw, ph), (235, 235, 235)); dd = ImageDraw.Draw(im); ys, xs = np.nonzero(dm)
    for yv, xv in zip(ys, xs):
        X, Y = xv * scl, yv * scl
        if ring: dd.ellipse([X - 14, Y - 14, X + 14, Y + 14], outline=(220, 0, 0), width=3)
        dd.rectangle([X - 1, Y - 1, X + 1, Y + 1], fill=(220, 0, 0))
    return im
can = Image.new('RGB', (2 * pw + 60, ph + 230), 'white'); d = ImageDraw.Draw(can)
d.text((20, 12), f'Same model, different hardware: track 11 crop ({n:,} px)', font=font(26, True), fill='black')
d.text((20, 52), 'Red = pixel got a different cluster ID', font=font(20), fill=(60, 60, 60))
cap = [f'GPU vs instance CPU: {int(d1.sum())} px differ', f'GPU vs box CPU: {int(d2.sum()):,} px ({100*d2.sum()/n:.2f}%)']
for i, (dm, ring) in enumerate([(d1, True), (d2, False)]):
    x = 20 + i * (pw + 20); can.paste(dmap(dm, ring), (x, 120)); d.text((x, 88), cap[i], font=font(21, True), fill='black')
mj = json.load(open(f'{P}/t11crop_box_cpu_vs_gpu_mapped.json'))
d.text((20, 130 + ph), 'Left: the 3 pixels are circled (too small to see otherwise).', font=font(18), fill=(60, 60, 60))
d.text((20, 156 + ph), f'Right: box CPU has AVX512, instance CPU does not → tiny rounding flips near-ties.', font=font(18), fill=(60, 60, 60))
d.text((20, 182 + ph), f'After mapping to classes: fire differs on {mj["fire"]["disagree_px"]} px, smoke on {mj["smoke"]["disagree_px"]} px (IoU ≥ {min(mj[k]["iou"] for k in ("fire","smoke","burnscar","background")):.4f}).', font=font(18), fill=(60, 60, 60))
save(can, 'parity.png')
print(json.dumps({'gpu_vs_instcpu': int(d1.sum()), 'gpu_vs_box': int(d2.sum()), 'n': n, 'fire_rank': fire_rank[:3]}))
