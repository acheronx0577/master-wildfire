"""Sentinel-2 L2A clear-day background (approved by Hades 2026-12-04: "Yes, get Sentinel-2").

Source: Element 84 Earth Search STAC (sentinel-2-l2a, public, no login); COGs on s3 sentinel-cogs (public).
Only the flight's bounding box is read, by HTTP range requests (rasterio /vsicurl/), not whole tiles.
Step 1 (aot): for candidate near-cloud-free dates, mean aerosol optical thickness (L2A AOT band) over the box, per
        date. Smoke raises AOT, so the smoke-free dates are the ones to use.
Step 2 (get): for the chosen dates, blue (B02), red (B04), nir (B8A), swir22 (B12) and the scene class (SCL) at 20 m,
        mosaicked per date onto one EPSG:4326 grid of about 20 m. Saved to data/sentinel2/s2_<date>.npz
        (data only; not in git).
usage: python -I code/s2_fetch.py aot | get YYYY-MM-DD [YYYY-MM-DD ...]
"""
import json, os, sys, urllib.request
import numpy as np
import rasterio
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.windows import from_bounds
from rasterio.transform import from_origin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "sentinel2"); os.makedirs(OUT, exist_ok=True)
BBOX = [-113.92, 45.15, -111.94, 45.92]                    # flight footprint + margin
STAC = "https://earth-search.aws.element84.com/v1/search"
DATES = ["2026-06-18", "2026-06-23", "2026-07-11", "2026-07-31", "2026-08-02", "2026-08-05", "2026-08-10"]
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR"); os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")

def items(date):
    q = {"collections": ["sentinel-2-l2a"], "bbox": BBOX, "datetime": f"{date}T00:00:00Z/{date}T23:59:59Z", "limit": 50}
    r = urllib.request.Request(STAC, json.dumps(q).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=120))["features"]

def read(href, dst_shape, dst_tf, resamp=Resampling.average):
    """Read the bbox part of one COG and reproject it onto the common lat/lon grid."""
    out = np.full(dst_shape, np.nan, np.float32)
    with rasterio.open("/vsicurl/" + href) as src:
        b = transform_bounds("EPSG:4326", src.crs, *BBOX)
        w = from_bounds(*b, src.transform).round_offsets().round_lengths()
        w = w.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        a = src.read(1, window=w).astype(np.float32); nd = src.nodata
        if nd is not None: a[a == nd] = np.nan
        reproject(a, out, src_transform=src.window_transform(w), src_crs=src.crs, dst_transform=dst_tf,
                  dst_crs="EPSG:4326", resampling=resamp, src_nodata=np.nan, dst_nodata=np.nan)
    return out

def grid(res_m):
    dlat = res_m / 111320.0; dlon = dlat / np.cos(np.radians(45.5))
    ny = int((BBOX[3] - BBOX[1]) / dlat) + 1; nx = int((BBOX[2] - BBOX[0]) / dlon) + 1
    return (ny, nx), from_origin(BBOX[0], BBOX[3], dlon, dlat), dlat, dlon

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "aot":
        shp, tf, *_ = grid(600)
        res = {}
        for d in DATES:
            fs = items(d); mos = np.full(shp, np.nan, np.float32); cc = []
            for f in fs:
                a = read(f["assets"]["aot"]["href"], shp, tf)
                mos = np.where(np.isnan(mos), a, mos); cc.append(round(f["properties"].get("eo:cloud_cover", -1), 2))
            v = mos * 0.001                                  # L2A AOT scale
            res[d] = {"tiles": len(fs), "cover_%": round(100 * float(np.isfinite(v).mean()), 1),
                      "aot_median": round(float(np.nanmedian(v)), 3), "aot_p90": round(float(np.nanpercentile(v, 90)), 3),
                      "cloud_cover": cc}
            print(d, res[d], flush=True)
        json.dump(res, open(os.path.join(OUT, "aot_by_date.json"), "w", encoding="utf-8"), indent=1)
    elif cmd == "get":
        shp, tf, dlat, dlon = grid(20)
        for d in sys.argv[2:]:
            fs = items(d); bands = {}
            for name, key, rs in [("blue", "blue", Resampling.average), ("red", "red", Resampling.average),
                                  ("nir", "nir08", Resampling.average), ("swir22", "swir22", Resampling.average),
                                  ("scl", "scl", Resampling.nearest)]:
                mos = np.full(shp, np.nan, np.float32)
                for f in fs:
                    a = read(f["assets"][key]["href"], shp, tf, rs); mos = np.where(np.isnan(mos), a, mos)
                bands[name] = mos if name == "scl" else (mos * 1e-4 - 0.1)   # L2A baseline >= 04.00: offset -1000
                print(d, name, "cover %.0f%%" % (100 * np.isfinite(mos).mean()), flush=True)
            np.savez_compressed(os.path.join(OUT, f"s2_{d}.npz"), **{k: (v.astype(np.float16) if k != "scl" else np.nan_to_num(v, nan=0).astype(np.uint8)) for k, v in bands.items()},
                                N=BBOX[3], W=BBOX[0], dlat=dlat, dlon=dlon, items=np.array([f["id"] for f in fs]))
