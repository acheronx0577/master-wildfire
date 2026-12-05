"""Score the self-learned maps against Hades's swath clicks (exported from out/clicktool/index.html).

usage: python -I code/score_clicks.py labels/hades_swath_clicks_YYYY-MM-DD.json
Each click is looked up at its exact (line, px) in out/final/tNN_classes.npz and, more leniently, anywhere in a
3x3 window (edges). Lat/lon come from the same npz (L1B geolocation). Writes out/final/click_score.json.
Honest-scoring rules: it only reports what the clicks say; no clicks means no score.
"""
import json, sys
from collections import defaultdict
import numpy as np

# which model codes count as agreeing with each click class (Hades decisions 2026-12-03)
OK = {"FIRE": {1}, "COLUMN_SMOKE": {6, 3}, "SMOKE": {3, 6}, "THIN_SMOKE": {3}, "VEIL": {2},
      "CLOUD": {7}, "LAND": {4}, "BURN_SCAR": {4}, "WATER": {5}}
CODE = {1: "FIRE", 2: "VEIL", 3: "SMOKE", 4: "LAND", 5: "WATER", 6: "COLUMN_SMOKE", 7: "CLOUD"}

src = json.load(open(sys.argv[1], encoding="utf-8")); clicks = src["clicks"]
if not clicks: sys.exit("no clicks: nothing to score")
cache, rows = {}, []
per = defaultdict(lambda: [0, 0, 0]); conf = defaultdict(lambda: defaultdict(int))
for c in clicks:
    t = c["track"]
    if t not in cache: cache[t] = np.load(f"out/final/t{t}_classes.npz")
    d = cache[t]; cl = d["classes"]; L, P = cl.shape; i, j = c["line"], c["px"]
    m = int(cl[i, j]); win = set(cl[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].ravel().tolist())
    exact = m in OK[c["cls"]]; near = bool(win & OK[c["cls"]])
    per[c["cls"]][0] += 1; per[c["cls"]][1] += exact; per[c["cls"]][2] += near
    conf[c["cls"]][CODE.get(m, str(m))] += 1
    rows.append({**c, "lat": round(float(d["lat"][i, j]), 6), "lon": round(float(d["lon"][i, j]), 6),
                 "model": CODE.get(m, str(m)), "model_conf": round(float(d["conf"][i, j]), 3), "exact": exact, "within_1px": near})
n = len(rows); ex = sum(r["exact"] for r in rows); nr = sum(r["within_1px"] for r in rows)
out = {"source": sys.argv[1], "n_clicks": n, "exact_agreement": round(ex / n, 3), "within_1px_agreement": round(nr / n, 3),
       "per_class": {k: {"n": v[0], "exact": round(v[1] / v[0], 3), "within_1px": round(v[2] / v[0], 3)} for k, v in per.items()},
       "confusion_click_to_model": {k: dict(v) for k, v in conf.items()}, "clicks": rows}
json.dump(out, open("out/final/click_score.json", "w", encoding="utf-8"), indent=1)
print(json.dumps({k: out[k] for k in ("n_clicks", "exact_agreement", "within_1px_agreement", "per_class")}, indent=1))
