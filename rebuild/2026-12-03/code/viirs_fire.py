"""Fire referee at 375 m: VIIRS active fires (NOAA enterprise I-band fire EDR, public buckets noaa-nesdis-{snpp,n20,n21}-pds,
no login), 2026-12-04. GOES-18 fire pixels are 2 km and miss small fires; VIIRS sees much smaller ones.
For one flight: every granule from S-NPP, NOAA-20 and NOAA-21 starting in [T0, T1] UTC is fetched; fire pixels inside
the flight's lat/lon box (+0.5 deg) are kept (data/viirs_fire/<tag>_fires.json). Then, per MASTER track:
  * MASTER interim fire pixels with a VIIRS fire within 1 / 3 km,
  * column-smoke (class 6) components with a VIIRS fire within COLUMN_RADIUS (the column rule's radius, in km).
usage: python code/viirs_fire.py TAG MAPS_DIR "L1B_GLOB" "YYYY-mm-dd HH:MM" "YYYY-mm-dd HH:MM"
Writes MAPS_DIR/viirs_fire.json.
"""
import datetime as dt, glob, json, os, re, sys, urllib.parse, urllib.request, xml.etree.ElementTree as ET
import h5py, numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import selflearn as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "data", "viirs_fire")
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
TAG, MAPS, PAT, T0, T1 = sys.argv[1:6]
t0, t1 = [dt.datetime.strptime(x, "%Y-%m-%d %H:%M") for x in (T0, T1)]
lat_all, lon_all = [], []
for f in sorted(glob.glob(PAT)):
    t = os.path.basename(f).split("_")[2]
    with np.load(f"{MAPS}/t{t}_classes.npz") as d: lat_all.append(d["lat"][::50, ::50]); lon_all.append(d["lon"][::50, ::50])
la = np.concatenate([x.ravel() for x in lat_all]); lo = np.concatenate([x.ravel() for x in lon_all])
box = (np.nanmin(la) - .5, np.nanmax(la) + .5, np.nanmin(lo) - .5, np.nanmax(lo) + .5)
cache = os.path.join(OUT, f"{TAG}_fires.json")
if os.path.exists(cache): fires = json.load(open(cache))
else:
    fires = []; os.makedirs(OUT, exist_ok=True)
    for sat, bucket in (("npp", "snpp"), ("n20", "n20"), ("n21", "n21")):
        base = f"https://noaa-nesdis-{bucket}-pds.s3.amazonaws.com"; pre = f"VIIRS_EFIRE_VIIRSI_EDR/{t0:%Y/%m/%d}/"; keys, tok = [], None
        while True:
            url = f"{base}/?list-type=2&prefix={pre}&max-keys=1000" + (f"&continuation-token={urllib.parse.quote(tok)}" if tok else "")
            x = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
            keys += [k.find(NS + "Key").text for k in x.iter(NS + "Contents")]
            tok = x.find(NS + "NextContinuationToken"); tok = tok.text if tok is not None else None
            if not tok: break
        for k in keys:
            s = dt.datetime.strptime(re.search(r"_s(\d{12})", k).group(1), "%Y%m%d%H%M")
            if not (t0 <= s <= t1): continue
            fn = os.path.join(OUT, os.path.basename(k))
            if not os.path.exists(fn): urllib.request.urlretrieve(f"{base}/{k}", fn)
            with h5py.File(fn, "r") as h:
                fl, fo, cf = h["FP_Latitude"][...], h["FP_Longitude"][...], h["FP_Confidence"][...]
            m = (fl >= box[0]) & (fl <= box[1]) & (fo >= box[2]) & (fo <= box[3])
            fires += [{"sat": sat, "time": f"{s:%Y-%m-%d %H:%M}", "lat": float(a), "lon": float(b), "conf": int(c)} for a, b, c in zip(fl[m], fo[m], cf[m])]
            if not m.any(): os.remove(fn)                             # keep only granules with fires in the box
    json.dump(fires, open(cache, "w"), indent=1)
print(f"{len(fires)} VIIRS fire pixels in box {np.round(box, 2).tolist()} ({sorted({f['time'] + ' ' + f['sat'] for f in fires})[:8]}...)", flush=True)
FL = np.array([[f["lat"], f["lon"]] for f in fires]) if fires else np.zeros((0, 2))
def nearest_km(lat, lon):
    if not len(FL): return np.full(lat.shape, np.inf)
    out = np.full(lat.shape, np.inf)
    for a, b in FL:
        d = 111.2 * np.hypot(lat - a, (lon - b) * np.cos(np.radians(a))); out = np.minimum(out, d)
    return out
res = {}
for f in sorted(glob.glob(PAT)):
    t = os.path.basename(f).split("_")[2]
    with np.load(f"{MAPS}/t{t}_classes.npz") as d: cls, lat, lon = d["classes"], d["lat"], d["lon"]
    c0 = lat.shape[1] // 2; dla, dlo = np.diff(lat[:, c0]), np.diff(lon[:, c0]) * np.cos(np.radians(np.nanmean(lat[:, c0])))
    px_km = 111.2 * float(np.nanmedian(np.hypot(dla, dlo)))                       # along-track pixel size (any heading)
    fi = np.argwhere(cls == 1); dfire = nearest_km(lat[cls == 1].astype(float), lon[cls == 1].astype(float)) if len(fi) else np.array([])
    col, n = ndi.label(cls == 6); comp = []
    for k in range(1, n + 1):
        ii = np.argwhere(col == k)
        if len(ii) < 50: continue
        sub = ii[:: max(1, len(ii) // 200)]
        comp.append((len(ii), float(nearest_km(lat[sub[:, 0], sub[:, 1]].astype(float), lon[sub[:, 0], sub[:, 1]].astype(float)).min())))
    rad_km = S.COLUMN_RADIUS_PX * px_km
    cp = np.argwhere(cls == 6); cp = cp[:: max(1, len(cp) // 5000)]            # per-pixel check (2026-12-05), sampled
    cpix = (round(100 * float((nearest_km(lat[cp[:, 0], cp[:, 1]].astype(float), lon[cp[:, 0], cp[:, 1]].astype(float)) <= rad_km).mean()), 1)
            if len(cp) and len(FL) else None)
    res[t] = {"column_px_each_within_radius_of_viirs_%": cpix,"master_fire_px": int(len(fi)), "fire_px_viirs_within_1km_%": round(100 * float((dfire <= 1).mean()), 1) if len(fi) else None,
              "fire_px_viirs_within_3km_%": round(100 * float((dfire <= 3).mean()), 1) if len(fi) else None,
              "column_px": int(sum(c[0] for c in comp)), "column_rule_radius_km": round(rad_km, 1),
              "column_px_with_viirs_fire_within_radius_%": round(100 * sum(c[0] for c in comp if c[1] <= rad_km) / max(1, sum(c[0] for c in comp)), 1) if comp else None}
    print(t, res[t], flush=True)
json.dump({"n_viirs_fires": len(fires), "box": [float(x) for x in box], "per_track": res}, open(f"{MAPS}/viirs_fire.json", "w"), indent=1)
