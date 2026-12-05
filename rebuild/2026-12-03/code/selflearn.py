"""Self-learning smoke / cloud / veil / land model for MASTER Sand Creek (flight 26-681-00 only).

Teacher = physics, plus Hades's swath clicks (option A, Hades 2026-12-04) for what physics cannot label
(faint haze over bright ground). Clicks enter as weighted extra samples (3x3 around each click, weight W_CLICK).
  1. auto-label: label only pixels where independent physics tests agree (TOP, VEIL, SMOKE, LAND, WATER);
     everything ambiguous, every class edge (eroded 2 px) and fire-adjacent pixels stay UNLABELED.
  2. learn: per-pixel gradient boosting on all 50 bands (reflectance / BT) + ratios + 5x5 texture.
  3. self-train: model labels the unlabeled pixels of training tracks; keep only p >= P_KEEP; retrain. Repeat.
  4. rule on top (Hades): TOP connected to fire -> column SMOKE; detached TOP -> CLOUD. FIRE stays frozen to v0
     (the 'hot' mask here is only used to exclude/anchor, it is not a fire product).
Held-out tracks (never trained on): 05, 09, 13, 18.
Usage: python code/selflearn.py
"""
import glob, json, os, sys, time
import numpy as np
from pyhdf import SD
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier

CLASSES = ["UNLAB", "TOP", "VEIL", "SMOKE", "LAND", "WATER"]   # 0..5
HELD = ["05", "09", "13", "18"]
P_KEEP, ROUNDS, PER_CLASS = 0.97, 0, 15000   # ROUNDS=0: self-training drifted thin smoke to land (run2.log)
HGB = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, l2_regularization=1.0)   # tunable by code/autoloop.py
VEIL_MIN_PX = 25
RNG = np.random.default_rng(0)
# physics-teacher thresholds (defaults = shipped rule). The instrument loop (code/instrument_loop.py) may tune them.
TEACH = dict(top_bt=278.0, top_r19=0.02, veil_btd=1.8, veil_r19=0.018, veil_bt_hi=290.0, thin_ex=0.045,
             # thin cloud over smoke (code/cloud_study.py, fit on CPL even passes): reflective at 1.88 um, where water
             # vapour hides everything low, AND colder at 5.26 um than this track's own clear-sky value (relative, so the
             # day's humidity drift and limb cooling do not count). Off by default (shipped rule unchanged).
             # 2026-12-04 instrument loop champion (iter06): ON with r188 > 0.022 (CPL even 66.4 -> 73.3, odd 61.4 -> 67.1)
             veil2_on=1, veil2_dep=-0.17, veil2_r188=0.022,
             # SIT-FUSE fusion (2026-12-04): 0 off, 1 cluster cloud probability as a model input, 2 also a VEIL teacher hint
             fuse_on=0, fuse_p=0.6, fuse_r188=0.012)
CLICK_FILE = "labels/hades_swath_clicks_2026-12-04_v2.json"   # local only, never in git
W_CLICK = 0.0   # 2026-12-04: clicks dropped from training (instrument loop iter01; Hades: clicks are one reviewer's opinion)
LAND_PLUME_GAP = 30                                          # px; see autolabel
CLICK_MAP = {"SMOKE": 3, "THIN_SMOKE": 3, "COLUMN_SMOKE": 1, "CLOUD": 1, "VEIL": 2, "LAND": 4, "BURN_SCAR": 4, "WATER": 5}
# FIRE clicks are not a model class (fire is the interim hot-pixel mask) and are skipped.

def click_samples(t, shape, keep=None, path=CLICK_FILE):
    """Flat pixel indices + labels for Hades's clicks on track t (3x3 neighbourhood each)."""
    if not path or not os.path.exists(path): return np.array([], int), np.array([], np.uint8)
    L, P = shape; idx, lab = [], []
    for c in json.load(open(path, encoding="utf-8"))["clicks"]:
        if c["track"] != t or c["cls"] not in CLICK_MAP or (keep and not keep(c)): continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                i, j = c["line"] + di, c["px"] + dj
                if 0 <= i < L and 0 <= j < P: idx.append(i * P + j); lab.append(CLICK_MAP[c["cls"]])
    return np.array(idx, int), np.array(lab, np.uint8)
OUT = "out/selflearn"; os.makedirs(OUT, exist_ok=True)

def planck_bt(L, lam):
    c1, c2 = 1.191042e8, 1.4387752e4
    with np.errstate(invalid="ignore", divide="ignore"):
        return c2 / (lam * np.log1p(c1 / (lam ** 5 * np.clip(L, 1e-6, None))))

def load(granule):
    if "_2669100_" in granule and os.environ.get("HADES_GO_691") != "2026-12-04":   # one-time test run, Hades's go 2026-12-04
        sys.exit("REFUSED 26-691-00")
    global _LAST_TRACK; _LAST_TRACK = os.path.basename(granule).split("_")[2]   # for the SIT-FUSE fusion layer
    sd = SD.SD(granule); r = sd.select("CalibratedData"); at = r.attributes(full=1)
    rad = r.get().astype(np.float32) * np.asarray(at["scale_factor"][0], np.float32)[None, :, None]
    rad = np.transpose(rad, (1, 0, 2))                                       # (50, L, P)
    sza = sd.select("SolarZenithAngle").get().astype(np.float32)
    if sza.max() > 1000: sza /= 100
    mu = np.cos(np.deg2rad(sza)).clip(0.05)
    esun = np.asarray(sd.select("SolarSpectralIrradiance").get(), np.float32)
    lam = np.asarray(sd.select("EffectiveCentralWavelength_IR_bands").get(), np.float32)
    b = np.empty_like(rad)
    b[:25] = np.pi * rad[:25] / (esun[:25, None, None] * mu)
    b[25:] = planck_bt(rad[25:], lam[25:, None, None])
    lat = sd.select("PixelLatitude").get().astype(np.float32); lon = sd.select("PixelLongitude").get().astype(np.float32)
    return b, mu, lat, lon

_LAST_TRACK = None
_SF_PROB = None

def sitfuse_cloudprob(shape, t=None):
    """Per-pixel cloud probability of the pixel's SIT-FUSE cluster (fine -> parent -> prior), learned from the CPL
    lidar on EVEN passes only (code/sitfuse_names.py). Clusters: out/sitfuse/tNN_clusters.npz (code/encode_track.py)."""
    global _SF_PROB
    if _SF_PROB is None:
        _SF_PROB = json.load(open("out/sitfuse_compare/cluster_cloud_prob.json", encoding="utf-8"))
    t = t or _LAST_TRACK; P = _SF_PROB
    with np.load(f"out/sitfuse/t{t}_clusters.npz") as z: par, chi = z["parent"].astype(int), z["child"].astype(int)
    fine = np.where(chi >= 0, par * 100 + chi, par * 100 + 99)
    lut_p = {int(k): v for k, v in P["parent"].items()}; lut_f = {int(k): v for k, v in P["fine"].items()}
    out = np.full(par.shape, P["prior"], np.float32)
    for k, v in lut_p.items(): out[par == k] = v
    for k, v in lut_f.items(): out[fine == k] = v
    out[par < 0] = P["prior"]
    assert out.shape == tuple(shape), (out.shape, shape)
    return out

def features(b, mu):
    r046, r065, r087, r193, r216 = b[0], b[4], b[8], b[17], b[20]
    bt11, bt12 = b[47], b[48]
    eps = 1e-4
    extra = [r065 / (r216 + eps), r046 / (r065 + eps), (r087 - r065) / (r087 + r065 + eps), bt11 - bt12, mu]
    tex = []
    for a in [r065, bt11, r193]:
        m = ndi.uniform_filter(a, 5); s = np.sqrt(np.clip(ndi.uniform_filter(a * a, 5) - m * m, 0, None))
        tex += [m, s]
    # 15x15 context: helps tell isolated cumulus from plume interiors
    tex += [ndi.uniform_filter(bt11, 15), ndi.uniform_filter(r065, 15)]
    ex = blue_excess(b)                                                         # appended last: gate indices unchanged
    tex += [ex, ndi.uniform_filter(ex, 15)]
    if TEACH.get("fuse_on", 0):                                                 # SIT-FUSE fusion: one extra, last channel
        tex += [sitfuse_cloudprob(b.shape[1:])]
    F = np.concatenate([b, np.stack(extra + tex)], 0).astype(np.float32)
    F[~np.isfinite(F)] = 0
    return F                                                                    # (n_feat, L, P)

V2 = dict(fire_ctx=1, column_from_fire=1, open_water=1, column_per_pixel=1)   # model v2 shipped 2026-12-04 (all 0 = model v1). See FINDINGS "model v2".
# column_per_pixel (Hades 2026-12-05): only cold-top pixels within COLUMN_RADIUS_PX of fire are column smoke; the rest of
# the same cloud body is detached cloud. Post-processing only: the trained model is unchanged.
SZA_MAX = 75.1   # highest solar zenith angle in the training flight 26-681-00 (32.4-75.0 deg) plus float margin. Not tuned: the data's limit.
TEACHER_OK = 0.95  # a track whose model-vs-teacher agreement falls below this is flagged: scene unlike the training flight

def out_of_domain(mu):
    """Pixels lit by a sun lower than anything in training (2026-12-04, after the 26-691-00 test: false thin cloud at
    solar zenith 76-91 deg). These get class 0 = NOT CLASSIFIED instead of a guess."""
    return mu < np.cos(np.radians(SZA_MAX))

def fire_mask(b):
    """INTERIM physics FIRE layer (Hades 2026-12-03), NOT the official v0 product.
    MODIS-style: absolute 3.9um / 11um tests, or a hot 3.9um pixel that stands out from its 11um BT and from
    its 15x15 neighbourhood. BT11 > 285 K excludes sunlit cold cloud tops (they reach ~336 K at 3.9um)."""
    bt39, bt11 = b[30], b[47]
    ctx = ndi.median_filter(bt39, 15)
    # Hades 2026-12-04: BT11 > 320 K counts only with a 3.9 um excess (> 10 K); without it, it is sun-heated ground
    warm = (bt11 > 320) & (bt39 - bt11 > 10)
    if V2["fire_ctx"]:   # v2: must also stand out from its 15x15 surroundings (bright sunlit ground does not; VIIRS check 28 Aug)
        warm &= (bt39 - ctx > 15)
    absolute = (bt39 > 360) | warm
    context = (bt39 > 330) & (bt39 - bt11 > 25) & (bt11 > 285) & (bt39 - ctx > 15)
    return absolute | context

def blue_excess(b):
    """Dark-target idea: smoke is ~transparent at 2.16um, so 2.16um shows the ground. For clear land blue follows
    2.16um; thin smoke ADDS blue. Excess = r046 - (A*r216 + B), line fit per track on the lower quartile of blue
    for land-like pixels (so hazy land does not lift the baseline). Hades 2026-12-03: thin haze over land = SMOKE."""
    r046, r065, r087, r216 = b[0], b[4], b[8], b[20]
    rat = r065 / (r216 + 1e-4); br = r046 / (r065 + 1e-4)
    cand = (rat < 1.35) & (br > 1.3) & (r065 < 0.2) & (r087 > 0.08) & (b[47] > 285)
    x, y = r216[cand], r046[cand]
    if x.size < 5000: return np.zeros_like(r046)
    q = np.quantile(x, np.linspace(0.02, 0.98, 25)); xc, yc = [], []
    for a, c in zip(q[:-1], q[1:]):
        m = (x >= a) & (x < c)
        if m.sum() > 200: xc.append(np.median(x[m])); yc.append(np.percentile(y[m], 25))
    A, B = np.polyfit(xc, yc, 1)
    ex = r046 - (A * r216 + B)
    # view-angle correction: path radiance grows toward the swath edges ('smile' of ~0.03-0.05 on clear ground,
    # found 2026-12-03). Remove the per-column lower-quartile baseline of clear-ground candidates.
    P = ex.shape[1]; edges = np.arange(0, P + 40, 40); cen, base = [], []
    for a in edges[:-1]:
        e = ex[:, a:a + 40][cand[:, a:a + 40]]
        if e.size > 500: cen.append(a + 20); base.append(np.percentile(e, 25))
    if len(cen) >= 4:
        prof = np.interp(np.arange(P), cen, base) - np.median(base)
        ex = ex - prof[None, :]
    return ex

def water_mask(b):
    """Port of the handoff v3 water rule: dark NIR/SWIR, NDWI >= 0, cooler than local land by >= 14 K, area >= 30 px."""
    r054, r065, r087, r160, r221, bt = b[2], b[4], b[8], b[11], b[21], b[47]
    loc = ndi.median_filter(bt[::4, ::4], 31); loc = np.kron(loc, np.ones((4, 4)))[:bt.shape[0], :bt.shape[1]]
    ndwi = (r054 - r087) / (r054 + r087 + 1e-4)
    w = ((r087 <= 0.09) & (r221 <= 0.035) & (r160 <= 0.07) & (ndwi >= 0) & (r087 / (r065 + 1e-4) <= 1.3)
         & (loc - bt >= 14) & (bt >= 275) & (b[17] < 0.015))
    if V2["open_water"]:   # v2: open sea has no warmer land around it; spectra alone (10 Sep ocean: r087 0.013, r160 0.005)
        w |= ((r087 <= 0.03) & (r160 <= 0.015) & (r221 <= 0.015) & (ndwi >= 0.3) & (bt >= 275) & (b[17] < 0.015))
    lab, _ = ndi.label(w); a = np.bincount(lab.ravel()); a[0] = 0
    return w & (a[lab] >= 30)

def bt526_depression(b):
    """BT(5.26 um) minus this track's clear-sky value per 40-px swath-column bin (75th percentile over pixels dark
    at 1.88 um, i.e. no high condensate). Negative = colder than clear sky at that view angle."""
    bt = ndi.median_filter(b[39], 3); clear = (b[16] < 0.010) & np.isfinite(bt); P = bt.shape[1]
    edges = np.arange(0, P + 40, 40); cen, ref = [], []
    for a in edges[:-1]:
        v = bt[:, a:a + 40][clear[:, a:a + 40]]
        if v.size > 500: cen.append(a + 20); ref.append(np.percentile(v, 75))
    if len(cen) < 2: return np.zeros_like(bt)
    return bt - np.interp(np.arange(P), cen, ref)[None, :]

def autolabel(b):
    r046, r065, r087, r193, r216, bt11, bt12 = b[0], b[4], b[8], b[17], b[20], b[47], b[48]
    bt = ndi.median_filter(bt11, 3); r19 = ndi.median_filter(r193, 3); btd = ndi.median_filter(bt11 - bt12, 5)
    hot = ndi.binary_dilation(bt11 > 320, iterations=5)
    if V2["column_from_fire"]:   # v2: 'fire-connected' means near a fire-mask pixel, not near any ground hotter than 320 K
        hot = ndi.binary_dilation(fire_mask(b), iterations=5)
    rat = r065 / (r216 + 1e-4); br = r046 / (r065 + 1e-4)
    ex = ndi.median_filter(blue_excess(b), 3)
    T = TEACH
    top = (bt < T['top_bt']) & (r19 > T['top_r19'])                   # cold + condensate signal
    veil = (btd > T['veil_btd']) & (r19 > T['veil_r19']) & (bt < T['veil_bt_hi']) & (bt > 280)   # widening to 1.5/0.016/279-291 tried 2026-12-03: speckle, reverted
    veil2 = np.zeros_like(veil)
    if T.get('veil2_on', 0):
        veil2 = (bt526_depression(b) < T['veil2_dep']) & (ndi.median_filter(b[16], 3) > T['veil2_r188']) & (bt > 280) & ~top
        veil = veil | veil2
    thick = (rat > 1.6) & (br < 1.25) & (r065 > 0.18) & (bt > 286) & (r19 < 0.015)
    thin = (ex > T['thin_ex']) & (bt > 285) & (r19 < 0.015) & ~top & ~veil   # thin smoke over land (Hades: counts as smoke)
    if T.get("fuse_on", 0) >= 2:   # teacher hint: cloud-like SIT-FUSE cluster + some 1.88 um signal
        veil3 = (sitfuse_cloudprob(bt.shape) >= T["fuse_p"]) & (ndi.median_filter(b[16], 3) > T["fuse_r188"]) & (bt > 280) & ~top
        veil = veil | veil3; veil2 = veil2 | veil3
    smoke = (thick | thin) & ~veil2
    land = (rat < 1.35) & (br > 1.3) & (r065 < 0.2) & (bt > 285) & (r19 < 0.013) & (r087 > 0.08) & (ex < 0.02)
    water = water_mask(b)                                              # v3-style lake test (ported 2026-12-03)
    lab = np.zeros(bt11.shape, np.uint8)
    # WATER restored 2026-12-03 with the v3 rule (one lake, 45.54N 113.62W, seen on tracks 02-09)
    for k, m in [(5, water), (4, land), (3, smoke), (2, veil), (1, top)]:
        m = ndi.binary_erosion(m, iterations=1 if k in (2, 5) else 2) & ~hot   # small classes eroded less; edges left to the model
        lab[m & (lab == 0)] = k
    conflict = (top.astype(int) + veil + smoke + land + water) > 1
    lab[conflict] = 0
    # 2026-12-04: no physics LAND within LAND_PLUME_GAP px of physics smoke/top. Faint haze beside plumes looks like
    # bright land spectrally; those land labels contradicted Hades's thin-smoke clicks. Model + clicks decide there.
    lab[(lab == 4) & ndi.binary_dilation((lab == 3) | (lab == 1), iterations=LAND_PLUME_GAP)] = 0
    return lab, hot

def sample(lab, n, extra_mask=None):
    idx = []
    for k in range(1, len(CLASSES)):
        w = np.flatnonzero(lab.ravel() == k)
        if len(w): idx.append(RNG.choice(w, min(n, len(w)), replace=False))
    return np.concatenate(idx) if idx else np.array([], int)

def gate(prob, classes, F2):
    """Physics plausibility: TOP/VEIL only where the pixel is cold or carries a water signal. F2 = (n_feat, N)."""
    bt11, r193, btd = F2[47], F2[17], F2[53]
    p = prob.copy()
    ci = {c: i for i, c in enumerate(classes)}
    if 1 in ci: p[(bt11 >= 285) | (r193 <= 0.012), ci[1]] = 0
    if 2 in ci:
        block = (bt11 >= 292) | (btd <= 1.0) | (r193 <= 0.012)
        if TEACH.get('veil2_on', 0):   # the thin-cloud-over-smoke signal also makes VEIL plausible
            block &= ~(F2[16] > TEACH['veil2_r188'])
        if TEACH.get("fuse_on", 0) >= 2:
            block &= ~((F2[-1] >= TEACH["fuse_p"]) & (F2[16] > TEACH["fuse_r188"]))
        p[block, ci[2]] = 0
    if 5 in ci: p[(F2[8] > 0.09) | (bt11 < 275) | (F2[20] > 0.05), ci[5]] = 0   # water must be dark in NIR/SWIR
    return p / p.sum(1, keepdims=True).clip(1e-9)

def despeckle(pred, prob, classes, k=2, min_px=None):
    """Veil specks smaller than min_px take their second-best class (VEIL strengthening, 2026-12-03)."""
    min_px = VEIL_MIN_PX if min_px is None else min_px
    lab, n = ndi.label(pred == k); a = np.bincount(lab.ravel()); a[0] = 10**9
    small = a[lab] < min_px
    if small.any():
        p = prob[small].copy(); p[:, list(classes).index(k)] = -1
        pred = pred.copy(); pred[small] = np.asarray(classes)[p.argmax(-1)]
    return pred

COLUMN_RADIUS_PX = 200   # Hades 2026-12-04 (was 15): cold tops up to ~6.6 km from fire are column smoke.
                          # Bounded by track 01 column top at 188 px and track 09 accepted detached puff at 236 px.

PLUME_REACH_PX = 100   # 2026-12-04: all of Hades's thin-smoke clicks are <= 97 px from physics plume

def plume_guard(pred, prob, classes, lab, b, reach=None):
    """SMOKE farther than `reach` px from physics smoke/top (teacher labels) AND without its own smoke signal
    (blue excess < 0.045 and 0.65/2.16 um < 1.6, i.e. below both teacher smoke tests) takes its second-best class.
    Added because click-weighted training turned bright clear valleys (track 01 north) into smoke."""
    reach = PLUME_REACH_PX if reach is None else reach
    plume = ndi.binary_fill_holes((lab == 3) | (lab == 1))   # unlabelled holes inside a plume are plume
    if not plume.any(): return pred
    weak = (blue_excess(b) < 0.045) & (b[4] / (b[20] + 1e-4) < 1.6)
    far = (pred == 3) & weak & (ndi.distance_transform_edt(~plume) > reach)
    if far.any():
        p = prob[far].copy(); p[:, list(classes).index(3)] = -1
        pred = pred.copy(); pred[far] = np.asarray(classes)[p.argmax(-1)]
    return pred

def apply_rule(pred, hot, radius=None):
    radius = COLUMN_RADIUS_PX if radius is None else radius
    top = pred == 1
    lab, n = ndi.label(top, structure=np.ones((3, 3)))
    final = pred.copy()                       # 1 TOP -> split below
    if n == 0: return final
    if not hot.any():
        final[top] = 7; return final
    dist = ndi.distance_transform_edt(~hot)   # Euclidean px distance to nearest hot pixel
    if V2.get("column_per_pixel", 0):          # per pixel: only the part of a cloud body near fire is column
        col = top & (dist <= radius)
    else:                                      # per body: a whole body is column if any of it is near fire
        mn = np.r_[np.inf, ndi.minimum(dist, lab, np.arange(1, n + 1))]
        col = top & (mn[lab] <= radius)
    final[col] = 6                            # 6 = COLUMN SMOKE (Hades rule)
    final[top & ~col] = 7                     # 7 = DETACHED CLOUD
    return final

def predict(model, F, b=None, chunk=200):
    """b given: WATER is allowed only within 3 px of a physics-confirmed water body (stops shadow/burn-scar false lakes)."""
    nf, L, P = F.shape; prob = np.zeros((L, P, len(model.classes_)), np.float32)
    for r0 in range(0, L, chunk):
        x = F[:, r0:r0 + chunk].reshape(nf, -1).T
        prob[r0:r0 + chunk] = gate(model.predict_proba(x), model.classes_, x.T).reshape(-1, P, len(model.classes_))
    ci = list(model.classes_)
    if b is not None and 5 in ci:
        ok = ndi.binary_dilation(water_mask(b), iterations=3)
        prob[~ok, ci.index(5)] = 0; prob /= prob.sum(-1, keepdims=True).clip(1e-9)
    return prob

EXTRA_FLIGHTS = []   # 2026-12-04 model v2: [(tag, "l1b_xxxx/MASTERL1B_*.hdf"), ...] - every track trains (teacher labels only)

def main(click_keep=None, out=OUT, heldout=True, click_path=CLICK_FILE, extra=None):
    t0 = time.time(); os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob("l1b/MASTERL1B_2668100_*.hdf"))
    tracks = {os.path.basename(f).split("_")[2]: f for f in files}
    train = [t for t in tracks if t not in HELD]
    extra = EXTRA_FLIGHTS if extra is None else extra
    n_sc = len(train)
    for tag, pat in extra:                       # other flights: keys 'tag:NN'; per-track sample scaled so each flight
        for f in sorted(glob.glob(pat)):         # weighs about as much as Sand Creek's training tracks in total
            k = f"{tag}:{os.path.basename(f).split('_')[2]}"; tracks[k] = f; train.append(k)
    print("train", train, "held", [t for t in HELD if t in tracks])
    X, y, wts, cache = [], [], [], {}
    for t in train:
        b, mu, *_ = load(tracks[t]); F = features(b, mu); lab, hot = autolabel(b)
        lab[out_of_domain(mu)] = 0                # never teach from pixels lit by a sun lower than Sand Creek's
        if ":" in t:
            nfl = sum(1 for u in train if u.split(":")[0] == t.split(":")[0])
            per = max(2000, int(PER_CLASS * n_sc / nfl))
            i = sample(lab, per); X.append(F.reshape(F.shape[0], -1)[:, i].T); y.append(lab.ravel()[i]); wts.append(np.ones(len(i)))
            cnt = {CLASSES[k]: int((lab == k).sum()) for k in range(len(CLASSES))}
            print(t, "auto-label counts", cnt, f"{time.time()-t0:.0f}s", flush=True); del F; continue
        i = sample(lab, PER_CLASS); X.append(F.reshape(F.shape[0], -1)[:, i].T); y.append(lab.ravel()[i]); wts.append(np.ones(len(i)))
        ci, cy = click_samples(t, lab.shape, click_keep, click_path)
        if len(ci):
            X.append(F.reshape(F.shape[0], -1)[:, ci].T); y.append(cy); wts.append(np.full(len(ci), W_CLICK))
            print(t, "click samples", len(ci), np.bincount(cy, minlength=6)[1:].tolist(), flush=True)
        w = np.flatnonzero(lab.ravel() == 0); w = RNG.choice(w, min(len(w), 200000), replace=False)
        cache[t] = F.reshape(F.shape[0], -1)[:, w].T.copy()   # unlabeled sample only (memory)
        del F
        cnt = {CLASSES[k]: int((lab == k).sum()) for k in range(len(CLASSES))}
        print(t, "auto-label counts", cnt, f"{time.time()-t0:.0f}s", flush=True)
    X = np.concatenate(X); y = np.concatenate(y); wts = np.concatenate(wts)
    log = {"rounds": []}
    for rnd in range(ROUNDS + 1):
        model = HistGradientBoostingClassifier(**HGB, random_state=0)
        model.fit(X, y, sample_weight=wts)
        print(f"round {rnd}: trained on {len(y)} px  class mix {np.bincount(y, minlength=6)[1:].tolist()}  {time.time()-t0:.0f}s", flush=True)
        rec = {"round": rnd, "n_train": int(len(y)), "mix": np.bincount(y, minlength=6)[1:].tolist()}
        if "09" in tracks:
            if "F09" not in globals() or globals().get("F09_key") != TEACH.get("fuse_on", 0):
                globals()["F09_key"] = TEACH.get("fuse_on", 0)
                b9, mu9, *_ = load(tracks["09"]); globals()["F09"] = features(b9, mu9); globals()["B09"] = b9; globals()["H09"] = autolabel(b9)[1]
            pr = predict(model, F09, B09); pd = despeckle(model.classes_[pr.argmax(-1)].astype(np.uint8), pr, model.classes_); fn = apply_rule(pd, H09)
            rec["t09_share_%"] = {n: round(100 * float((fn == k).mean()), 2) for k, n in
                                 [(6, "column_smoke"), (7, "detached_cloud"), (2, "veil"), (3, "smoke"), (4, "land"), (5, "water")]}
            np.save(f"{out}/t09_final_round{rnd}.npy", fn)
        print(rec, flush=True); log["rounds"].append(rec)
        if rnd == ROUNDS: break
        # self-training: confident predictions on pixels physics left unlabeled
        Xn, yn = [], []
        for t, xs in cache.items():
            p = gate(model.predict_proba(xs), model.classes_, xs.T)
            keep = np.flatnonzero(p.max(1) >= P_KEEP)
            keep = RNG.choice(keep, min(len(keep), 30000), replace=False)    # proportional, no per-class forcing
            Xn.append(xs[keep]); yn.append(model.classes_[p[keep].argmax(1)].astype(np.uint8))
        X = np.concatenate([X] + Xn); y = np.concatenate([y] + yn); wts = np.concatenate([wts, np.ones(sum(map(len, yn)))])
    del cache
    import pickle; pickle.dump(model, open(f"{out}/model.pkl", "wb"))   # our own model file, not downloaded
    if not heldout: return model
    res = {}
    for t in [t for t in HELD if t in tracks]:
        b, mu, lat, lon = load(tracks[t]); F = features(b, mu); lab, hot = autolabel(b)
        prob = predict(model, F, b); pred = despeckle(model.classes_[prob.argmax(-1)].astype(np.uint8), prob, model.classes_); conf = prob.max(-1)
        pred = plume_guard(pred, prob, model.classes_, lab, b)
        final = apply_rule(pred, hot)
        np.savez_compressed(f"{out}/t{t}_pred.npz", pred=pred, final=final, conf=conf.astype(np.float16), autolab=lab, hot=hot)
        m = lab > 0
        res[t] = {"agree_with_autolabels_on_heldout": round(float((pred[m] == lab[m]).mean()), 4),
                  "frac_pixels_autolabeled": round(float(m.mean()), 3),
                  "share_%": {n: round(100 * float((final == k).mean()), 2) for k, n in
                              [(6, "column_smoke"), (7, "detached_cloud"), (2, "veil"), (3, "smoke"), (4, "land"), (5, "water")]},
                  "mean_conf_unlabeled": round(float(conf[~m].mean()), 3)}
        print(t, res[t], flush=True)
    log["heldout"] = res; log["seconds"] = round(time.time() - t0)
    log["click_file"] = click_path; log["w_click"] = W_CLICK
    json.dump(log, open(f"{out}/results.json", "w"), indent=1)

if __name__ == "__main__":
    main()
