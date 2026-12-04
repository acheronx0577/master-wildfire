"""Regrid out/final/tNN_classes.npz (raw swath) to GeoTIFFs on a regular lat/lon grid (EPSG:4326).

Nearest neighbour (class codes must not be blended); a grid cell farther than 1.5 swath pixels from any swath
pixel stays 0 (nodata). Writes out/geotiff/tNN_classes.tif (uint8, colour table) and tNN_conf.tif (float32),
plus out/geotiff/index.json with per-track bounds, cell size and class pixel counts.
Class codes: 1 FIRE (INTERIM hot-pixel mask), 2 VEIL, 3 SMOKE, 4 LAND, 5 WATER, 6 COLUMN SMOKE, 7 DETACHED CLOUD.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures  # archive pictures before overwriting (Hades: lose none)
import glob, json, os
import numpy as np, rasterio
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

NAMES = {1: "fire_interim", 2: "veil", 3: "smoke", 4: "land", 5: "water", 6: "column_smoke", 7: "detached_cloud"}
CMAP = {0: (0, 0, 0, 0), 1: (255, 34, 34, 255), 2: (255, 238, 85, 255), 3: (217, 178, 111, 255), 4: (46, 158, 60, 255),
        5: (30, 90, 255, 255), 6: (255, 153, 0, 255), 7: (51, 221, 255, 255)}
os.makedirs("out/geotiff", exist_ok=True)
index = {}
for f in sorted(glob.glob("out/final/t*_classes.npz")):
    t = os.path.basename(f)[1:3]; d = np.load(f)
    cls, conf, lat, lon = d["classes"], d["conf"].astype(np.float32), d["lat"].astype(np.float64), d["lon"].astype(np.float64)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)
    lat0 = np.nanmean(lat[ok]); kx = np.cos(np.radians(lat0))            # metres-ish local plane for the KD-tree
    # cell size = median along-track / cross-track pixel spacing (degrees of latitude)
    dy = np.nanmedian(np.hypot(np.diff(lat, axis=0), np.diff(lon, axis=0) * kx))
    dx = np.nanmedian(np.hypot(np.diff(lat, axis=1), np.diff(lon, axis=1) * kx))
    res = float(min(dx, dy))
    W, E, S, N = lon[ok].min(), lon[ok].max(), lat[ok].min(), lat[ok].max()
    nx = int(np.ceil((E - W) * kx / res)) + 1; ny = int(np.ceil((N - S) / res)) + 1
    resx = res / kx
    tree = cKDTree(np.c_[lat[ok], lon[ok] * kx])
    gy, gx = np.mgrid[0:ny, 0:nx]
    glat = N - (gy + .5) * res; glon = W + (gx + .5) * resx
    dist, idx = tree.query(np.c_[glat.ravel(), glon.ravel() * kx], distance_upper_bound=1.5 * max(dx, dy))
    hit = np.isfinite(dist)
    out_c = np.zeros(ny * nx, np.uint8); out_c[hit] = cls[ok][idx[hit]]
    out_f = np.full(ny * nx, np.nan, np.float32); out_f[hit] = conf[ok][idx[hit]]
    tr = from_origin(W, N, resx, res)
    prof = dict(driver="GTiff", height=ny, width=nx, count=1, crs="EPSG:4326", transform=tr, compress="deflate", tiled=True)
    with rasterio.open(f"out/geotiff/t{t}_classes.tif", "w", dtype="uint8", nodata=0, **prof) as w:
        w.write(out_c.reshape(ny, nx), 1); w.write_colormap(1, CMAP)
        w.update_tags(classes=json.dumps(NAMES), source="MASTER 26-681-00 self-learned model; FIRE is INTERIM hot-pixel mask",
                      flight="26-681-00", track=t)
    with rasterio.open(f"out/geotiff/t{t}_conf.tif", "w", dtype="float32", nodata=np.nan, **prof) as w:
        w.write(out_f.reshape(ny, nx), 1)
    index[t] = {"bounds_WSEN": [round(float(v), 5) for v in (W, S, E, N)], "cell_deg_lat": round(res, 7),
                "cell_m_approx": round(res * 111320, 1), "shape": [ny, nx],
                "swath_px": {n: int((cls == k).sum()) for k, n in NAMES.items()}}
    print(t, index[t]["shape"], index[t]["cell_m_approx"], "m", flush=True)
json.dump(index, open("out/geotiff/index.json", "w"), indent=1)
