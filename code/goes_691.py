"""GOES-18 referees for the ONE-TIME 26-691-00 test run (8 Sep 2026): ADP smoke, ACM cloud mask, FDC fire, ACHA cloud-top
height, each the scan nearest each track's mid-time (public noaa-goes18 bucket, same code as for 26-681-00).
Files: data/goes18/<product>/, list data/goes18/fetched_691.json. Scores: out/f691/goes_score.json, out/f691/acha_compare.json.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import datetime as dt, glob, json, os, urllib.request
import goes_fetch as G, goes_referee as R, acha_referee as A
from pyhdf import SD

ROOT = G.ROOT; R.FINAL_DIR = A.FINAL_DIR = os.path.join("out", "f691")
PRODS = ["ABI-L2-ADPC", "ABI-L2-ACMC", "ABI-L2-FDCC", "ABI-L2-ACHAC"]
fj = os.path.join(G.OUT, "fetched_691.json"); got = json.load(open(fj)) if os.path.exists(fj) else {}
p = lambda s: dt.datetime.strptime(s, "%Y%m%d %H%M%S").replace(tzinfo=dt.timezone.utc)
for f in sorted(glob.glob(os.path.join(ROOT, "l1b_691", "MASTERL1B_2669100_*.hdf"))):
    a = SD.SD(f).attributes(); t = os.path.basename(f).split("_")[2]
    mid = p(a["begin_date"]) + (p(a["end_date"]) - p(a["begin_date"])) / 2; got.setdefault(t, {})["mid"] = mid.isoformat()
    for prod in PRODS:
        key, size = G.nearest(prod, mid); d = os.path.join(G.OUT, prod); os.makedirs(d, exist_ok=True)
        fn = os.path.join(d, os.path.basename(key))
        if not os.path.exists(fn) or os.path.getsize(fn) != size: urllib.request.urlretrieve(f"{G.BUCKET}/{key}", fn)
        got[t][prod] = {"file": os.path.relpath(fn, ROOT).replace("\\", "/"), "dt_s": round((G.start_time(key) - mid).total_seconds())}
    print(t, {k: v["dt_s"] for k, v in got[t].items() if k != "mid"}, flush=True)
json.dump(got, open(fj, "w", encoding="utf-8"), indent=1)
res = {t: R.score_track(t, {k: v for k, v in info.items() if k != "ABI-L2-ACHAC"})[0] for t, info in sorted(got.items())}
summ = R.summarize(res); print(json.dumps(summ, indent=1))
json.dump({"summary": summ, "per_track": res}, open(os.path.join(ROOT, "out", "f691", "goes_score.json"), "w"), indent=1)
ach = A.score(A.maps_from(os.path.join(ROOT, "out", "f691")), got); print("ACHA", json.dumps(ach))
json.dump({"H_KM": A.H_KM, "shipped_frozen": ach}, open(os.path.join(ROOT, "out", "f691", "acha_compare.json"), "w"), indent=1)
