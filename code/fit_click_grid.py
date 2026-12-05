"""Fit the unknown click grid -> raw swath mapping without the class4 georeference.

Model: full-track Fire-D grid coords  gr = sr*row + orow,  gc = sc*col + ocol  (axis-aligned affine, 4 params).
Fit on 'anchor' clicks only: 8 column clicks (bright+cold) and 17 LAND clicks (dark+warm).
Validate on held-out clicks never used in the fit: 22 SMOKE (warm at 11um, not dark land) and 5 BURN_SCAR (dark).
A mapping is trusted only if the best solution is clearly ahead of the runner-up AND the held-out checks pass.
"""
import json, numpy as np
from scipy.spatial import cKDTree

XR, YR = 0.000269820637507, 0.000269943010408
ph = np.load("out/t09_phys.npz"); lat, lon = ph["lat"], ph["lon"]; b5, bt = ph["refl_B05"], ph["bt_B48"]
v = json.load(open("labels/hades_labels_v2_2026-12-03.json")); L = v["labels"]; col_ids = {c["id"] for c in v["changes"]}
r = np.array([l["row"] for l in L], float); c = np.array([l["col"] for l in L], float)
kind = np.array(["COL" if l["id"] in col_ids else l["label"] for l in L])

# lookup: full-track grid cell -> nearest swath pixel (or -1 if > 60 m away = outside swath)
H, W = int((lat.max() - lat.min()) / YR) + 2, int((lon.max() - lon.min()) / XR) + 2
k = np.cos(np.deg2rad(lat.mean())); tree = cKDTree(np.c_[lon.ravel() * k, lat.ravel()])
gy, gx = np.mgrid[0:H:2, 0:W:2]                                   # 2-cell sampling keeps it fast
d, idx = tree.query(np.c_[(lon.min() + (gx.ravel() + .5) * XR) * k, lat.max() - (gy.ravel() + .5) * YR], workers=-1)
idx[d * 111_000 > 60] = -1; LUT = idx.reshape(gy.shape)
B5 = np.append(b5.ravel(), np.nan); BT = np.append(bt.ravel(), np.nan)

def lookup(gr, gc):
    i = np.clip((gr / 2).astype(int), 0, LUT.shape[0] - 1); j = np.clip((gc / 2).astype(int), 0, LUT.shape[1] - 1)
    q = LUT[i, j]; out = (gr < 0) | (gc < 0) | (gr >= H) | (gc >= W); q[out] = -1
    return B5[q], BT[q]

anc = (kind == "COL") | (kind == "LAND")
def anchor_score(b, t):
    ok = np.where(kind[anc] == "COL", (b > 0.35) & (t < 290), (b < 0.2) & (t > 288))
    return ok.sum(axis=-1)

res = []
for sr in np.arange(0.8, 2.01, 0.05):
    for sc in np.arange(0.8, 1.31, 0.02):
        orow = np.arange(-600, 801, 10)[:, None, None]; ocol = np.arange(-800, 801, 10)[None, :, None]
        b, t = lookup(sr * r[anc] + orow, sc * c[anc] + ocol)
        s = anchor_score(b, t)
        i, j = np.unravel_index(np.argmax(s), s.shape)
        res.append((int(s[i, j]), round(sr, 2), round(sc, 2), int(orow[i, 0, 0]), int(ocol[0, j, 0])))
res.sort(reverse=True)
print("top fits (anchor score /25, sr, sc, orow, ocol):"); [print(" ", x) for x in res[:8]]
s, sr, sc, orow, ocol = res[0]
b, t = lookup(sr * r + orow, sc * c + ocol)
for kd in ["COL", "LAND", "SMOKE", "BURN_SCAR"]:
    m = kind == kd
    print(f"{kd:9s} n={m.sum():2d}  refl0.65 median {np.nanmedian(b[m]):.3f}  BT11 median {np.nanmedian(t[m]):.1f}  outside swath {np.isnan(b[m]).sum()}")
held_smoke = np.nanmean((t[kind == "SMOKE"] > 285) & (b[kind == "SMOKE"] > 0.1))
held_burn = np.nanmean(b[kind == "BURN_SCAR"] < 0.15)
print(f"held-out: SMOKE warm & not-dark {held_smoke:.2f}   BURN dark {held_burn:.2f}")
json.dump({"best": res[0], "runner_up": res[1], "held_out_smoke_ok": float(held_smoke), "held_out_burn_ok": float(held_burn)},
          open("labels/click_grid_fit.json", "w"), indent=1)
