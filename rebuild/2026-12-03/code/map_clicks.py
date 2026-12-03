"""Map Hades's clicks (row/col on the Fire-D EPSG:4326 grid) back to raw swath (line, px) for track 09.

Grid: north-up, x=0.000269820637507 deg, y=0.000269943010408 deg (repo/scripts/swath_to_fired_grid.py),
origin assumed at (min lon, max lat) of the swath (GDAL warp default). The origin is then checked by
searching integer offsets: it must put the 8 column clicks on bright+cold pixels and LAND clicks on dark+warm ones.
Writes labels/clicks_t09_swath.json (v2 labels, plus swath line/px and offset used).
"""
import json, numpy as np
from scipy.spatial import cKDTree

XR, YR = 0.000269820637507, 0.000269943010408
ph = np.load("out/t09_phys.npz"); lat, lon = ph["lat"], ph["lon"]
v2 = json.load(open("labels/hades_labels_v2_2026-12-03.json")); L = v2["labels"]
column_ids = {c["id"] for c in v2["changes"]}
k = np.cos(np.deg2rad(lat.mean()))
tree = cKDTree(np.c_[lon.ravel() * k, lat.ravel()])
r = np.array([l["row"] for l in L]); c = np.array([l["col"] for l in L])

def locate(dr, dc):
    lo = lon.min() + (c + dc + 0.5) * XR; la = lat.max() - (r + dr + 0.5) * YR
    d, i = tree.query(np.c_[lo * k, la])
    return np.unravel_index(i, lat.shape), d * 111_000

def score(idx):
    b5 = ph["refl_B05"][idx]; bt = ph["bt_B48"][idx]; s = 0
    for j, l in enumerate(L):
        if l["id"] in column_ids: s += (b5[j] > 0.4) and (bt[j] < 285)
        elif l["label"] == "LAND": s += (b5[j] < 0.2) and (bt[j] > 285)
    return s

best = max(((score(locate(dr, dc)[0]), dr, dc) for dr in range(-30, 31, 3) for dc in range(-30, 31, 3)))
_, dr0, dc0 = best
best = max(((score(locate(dr, dc)[0]), dr, dc) for dr in range(dr0 - 3, dr0 + 4) for dc in range(dc0 - 3, dc0 + 4)))
s0 = score(locate(0, 0)[0])
s, dr, dc = best
idx, dist = locate(dr, dc)
print(f"consistency at origin offset 0,0: {s0}/25   best: {s}/25 at d_row={dr}, d_col={dc}; max snap dist {dist.max():.0f} m")
out = []
for j, l in enumerate(L):
    li, pi = int(idx[0][j]), int(idx[1][j])
    out.append({**l, "swath_line": li, "swath_px": pi, "snap_m": round(float(dist[j]), 1),
                "refl065": round(float(ph["refl_B05"][li, pi]), 3), "bt11": round(float(ph["bt_B48"][li, pi]), 1),
                "was_column_cloud": l["id"] in column_ids})
json.dump({"grid_offset_rows_cols": [dr, dc], "consistency": f"{s}/25", "clicks": out},
          open("labels/clicks_t09_swath.json", "w"), indent=1)
for o in out:
    if o["was_column_cloud"] or o["label"] == "LAND":
        print(o["id"], o["label"], "col" if o["was_column_cloud"] else "", o["swath_line"], o["swath_px"], o["refl065"], o["bt11"])
