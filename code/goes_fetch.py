"""Download GOES-18 ABI L2 products nearest each MASTER track's mid-time (approved by Hades 2026-12-04).

Source: NOAA Open Data on AWS, bucket noaa-goes18 (public, no login). CONUS sector, mode 6.
  ABI-L2-ADPC  aerosol detection (smoke / dust flags), every 10 min
  ABI-L2-ACMC  clear-sky (cloud) mask, every 5 min
  ABI-L2-FDCC  fire detection and characterisation, every 5 min
Files go to data/goes18/<product>/ (downloaded data only; no code there). Writes data/goes18/fetched.json.
"""
import datetime as dt, json, os, re, sys, urllib.request, xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUCKET = "https://noaa-goes18.s3.amazonaws.com"
PRODUCTS = ["ABI-L2-ADPC", "ABI-L2-ACMC", "ABI-L2-FDCC"] + (sys.argv[1:] if __name__ == "__main__" else [])   # extra: e.g. ABI-L2-ACHAC (cloud-top height, 2026-12-04)
OUT = os.path.join(ROOT, "data", "goes18")
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_cache = {}

def listing(prod, when):
    pre = f"{prod}/{when:%Y}/{when.timetuple().tm_yday:03d}/{when:%H}/"
    if pre not in _cache:
        x = ET.fromstring(urllib.request.urlopen(f"{BUCKET}/?list-type=2&prefix={pre}", timeout=60).read())
        _cache[pre] = [(k.find(NS + "Key").text, int(k.find(NS + "Size").text)) for k in x.iter(NS + "Contents")]
    return _cache[pre]

def start_time(key):
    s = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key).groups()
    return dt.datetime(int(s[0]), 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=int(s[1]) - 1, hours=int(s[2]), minutes=int(s[3]), seconds=int(s[4]))

def nearest(prod, t):
    cands = []
    for h in (-1, 0, 1):
        cands += listing(prod, t + dt.timedelta(hours=h))
    return min(cands, key=lambda c: abs((start_time(c[0]) - t).total_seconds()))

if __name__ == "__main__":
    tt = json.load(open(os.path.join(ROOT, "out", "track_times.json"), encoding="utf-8"))
    p = lambda s: dt.datetime.strptime(s, "%Y%m%d %H%M%S").replace(tzinfo=dt.timezone.utc)
    fj = os.path.join(OUT, "fetched.json")
    got = json.load(open(fj, encoding="utf-8")) if os.path.exists(fj) else {}
    for t, (b, e) in sorted(tt.items()):
        mid = p(b) + (p(e) - p(b)) / 2; got.setdefault(t, {})["mid"] = mid.isoformat()
        for prod in PRODUCTS:
            key, size = nearest(prod, mid); d = os.path.join(OUT, prod); os.makedirs(d, exist_ok=True)
            fn = os.path.join(d, os.path.basename(key))
            if not os.path.exists(fn) or os.path.getsize(fn) != size:
                urllib.request.urlretrieve(f"{BUCKET}/{key}", fn)
            got[t][prod] = {"file": os.path.relpath(fn, ROOT).replace("\\", "/"), "dt_s": round((start_time(key) - mid).total_seconds())}
        print(t, {k: v["dt_s"] for k, v in got[t].items() if k != "mid"}, flush=True)
    json.dump(got, open(os.path.join(OUT, "fetched.json"), "w", encoding="utf-8"), indent=1)
