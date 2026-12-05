"""Third, untouched referee (2026-12-04): GOES-18 cloud-top height (ABI-L2-ACHAC, about 10 km pixels).

Used to settle the SIT-FUSE fusion question: CPL steering passes said "tie", the hidden CPL passes said "+3". ACHA was
never used for tuning, naming or guardrails, so it is independent of both.
Parallax: GOES views this area at about 60 deg, so a cloud top at height h appears displaced by about h * tan(60 deg)
on the GOES grid. Every MASTER pixel is therefore looked up where a cloud at H_KM above it would appear (the ABI
fixed-grid projection with the Earth radius raised by H_KM). The CPL cloud tops are 6.3-9.5 km, so H_KM = 7.5.
Per ACHA pixel (all MASTER pixels that map to it, every 3rd pixel):
  model cloud fraction = share of VEIL / COLUMN / DETACHED CLOUD pixels (codes 2, 6, 7).
  GOES high cloud = HT >= 5 km;  GOES no cloud = HT missing (ACHA only retrieves where its mask says cloud).
Scores: hit = GOES-high pixels with model cloud fraction >= 0.3; false alarm = GOES-no-cloud pixels with >= 0.3.
usage: python -I code/acha_referee.py NAME=path/to/maps(.npz dir or finals.npz) [NAME=...]
Writes out/goes/acha_compare.json.
"""
import json, os, sys
import h5py
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL_DIR = os.path.join("out", "final")   # where tNN_classes.npz (with lat/lon) live
H_KM = 7.5

def geos_index(f, lat, lon, h_m=0.0):
    p = f["goes_imager_projection"].attrs
    a, b = float(p["semi_major_axis"][0]), float(p["semi_minor_axis"][0]); H = float(p["perspective_point_height"][0]) + a
    l0 = np.radians(float(p["longitude_of_projection_origin"][0])); e2 = (a * a - b * b) / (a * a)
    phi = np.arctan((b * b) / (a * a) * np.tan(np.radians(lat))); lam = np.radians(lon)
    rc = b / np.sqrt(1 - e2 * np.cos(phi) ** 2) + h_m
    sx = H - rc * np.cos(phi) * np.cos(lam - l0); sy = -rc * np.cos(phi) * np.sin(lam - l0); sz = rc * np.sin(phi)
    x = np.arcsin(-sy / np.sqrt(sx * sx + sy * sy + sz * sz)); y = np.arctan(sz / sx)
    X, Y = f["x"].attrs, f["y"].attrs
    return (np.rint((y - Y["add_offset"][0]) / Y["scale_factor"][0]).astype(int),
            np.rint((x - X["add_offset"][0]) / X["scale_factor"][0]).astype(int))

def maps_from(path):
    if path.endswith(".npz"):
        with np.load(path) as z: return {k[1:]: z[k] for k in z.files}
    out = {}
    for f in sorted(os.listdir(path)):
        if f.endswith("_classes.npz"):
            with np.load(os.path.join(path, f)) as z: out[f[1:3]] = z["classes"]
    return out

def score(maps, fetched, step=3):
    tot = {"high": 0, "high_hit": 0, "none": 0, "none_fa": 0, "low": 0, "low_cloud": 0}
    for t, info in sorted(fetched.items()):
        if t not in maps or "ABI-L2-ACHAC" not in info: continue
        with np.load(os.path.join(ROOT, FINAL_DIR, f"t{t}_classes.npz")) as d:
            lat, lon = d["lat"][::step, ::step].astype(np.float64), d["lon"][::step, ::step].astype(np.float64)
        cls = maps[t][::step, ::step]; ok = np.isfinite(lat) & np.isfinite(lon)
        with h5py.File(os.path.join(ROOT, info["ABI-L2-ACHAC"]["file"]), "r") as f:
            r, c = geos_index(f, lat[ok], lon[ok], H_KM * 1000); raw = f["HT"][...]
            sc = float(f["HT"].attrs["scale_factor"][0]); fill = int(f["HT"].attrs["_FillValue"][0])
        inside = (r >= 0) & (r < raw.shape[0]) & (c >= 0) & (c < raw.shape[1]); r, c, cl = r[inside], c[inside], cls[ok][inside]
        key = r * 10000 + c; u, inv = np.unique(key, return_inverse=True); n = np.bincount(inv)
        frac = np.bincount(inv, np.isin(cl, [2, 6, 7]).astype(float)) / n
        ht = raw[u // 10000, u % 10000]; valid = ht != fill; hkm = np.where(valid, ht * sc / 1000, np.nan)
        full = n >= 0.5 * np.median(n)
        high = full & valid & (hkm >= 5); none = full & ~valid; low = full & valid & (hkm < 5)
        tot["high"] += int(high.sum()); tot["high_hit"] += int((high & (frac >= 0.3)).sum())
        tot["none"] += int(none.sum()); tot["none_fa"] += int((none & (frac >= 0.3)).sum())
        tot["low"] += int(low.sum()); tot["low_cloud"] += int((low & (frac >= 0.3)).sum())
    tot["hit_%"] = round(100 * tot["high_hit"] / max(tot["high"], 1), 1)
    tot["false_alarm_%"] = round(100 * tot["none_fa"] / max(tot["none"], 1), 1)
    tot["low_called_cloud_%"] = round(100 * tot["low_cloud"] / max(tot["low"], 1), 1)
    return tot

if __name__ == "__main__":
    fetched = json.load(open(os.path.join(ROOT, "data", "goes18", "fetched.json"), encoding="utf-8"))
    res = {}
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1); res[name] = score(maps_from(os.path.join(ROOT, path)), fetched)
        print(name, json.dumps(res[name]), flush=True)
    json.dump({"H_KM": H_KM, **res}, open(os.path.join(ROOT, "out", "goes", "acha_compare.json"), "w", encoding="utf-8"), indent=1)
