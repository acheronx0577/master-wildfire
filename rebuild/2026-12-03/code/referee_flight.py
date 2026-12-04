"""Score a frozen-model run on ANY MASTER flight with the same referees as 26-681-00 (2026-12-04).
  CPL lidar: the public feature-type and 1064 nm quicklooks (same pixel layout as 11 Aug, checked per image size);
             panel start/end times are read off each image's axis labels and given here.
  GOES-18:   ADP smoke, ACM cloud mask, FDC fire, ACHA cloud-top height, nearest scan to each track's mid-time.
Class 0 (not classified: sun too low) counts as NOT agreeing in 'all columns' and is left out in 'classified columns'.
usage: python code/referee_flight.py MAPS_DIR "L1B_GLOB" FTYPE_PNG B1064_PNG "P1_START" "P1_END" "P2_START" "P2_END"
  times as "YYYY-mm-dd HH:MM:SS" (UTC). Writes MAPS_DIR/referees.json and MAPS_DIR/cpl_vs_master.png.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import datetime as dt, glob, json, os, sys, urllib.request
import numpy as np
from PIL import Image
from pyhdf import SD
import cpl_referee as C, cpl_strength as CS, goes_fetch as G, goes_referee as R, acha_referee as A

MAPS, PAT, FT, B1064, p1a, p1b, p2a, p2b = sys.argv[1:9]
assert Image.open(FT).size == (2728, 1398) and Image.open(B1064).size == (2766, 1266), "quicklook layout differs from 11 Aug"
C.OUT = MAPS; C.IMG = FT; C.PANELS = [((180, 612), p1a, p1b), ((901, 1334), p2a, p2b)]
CS.IMG = B1064; CS.PANELS = [((163, 599), p1a, p1b), ((766, 1202), p2a, p2b)]
R.FINAL_DIR = A.FINAL_DIR = MAPS
P = lambda s: dt.datetime.strptime(s, "%Y%m%d %H%M%S").replace(tzinfo=dt.timezone.utc)
trk, mids = {}, {}
for f in sorted(glob.glob(PAT)):
    a = SD.SD(f).attributes(); t = os.path.basename(f).split("_")[2]
    trk[t] = (P(a["begin_date"]).timestamp(), P(a["end_date"]).timestamp()); mids[t] = P(a["begin_date"]) + (P(a["end_date"]) - P(a["begin_date"])) / 2
get = lambda t: np.load(f"{MAPS}/t{t}_classes.npz")["classes"]
out = {}
# --- CPL
c = C.decode(); res, rows = C.score(get, trk=trk, c=c)
out["cpl_all_columns"] = {k: res[k] for k in ("n_columns", "agree_%", "balanced_agree_%")} | {"per_class": {k: v["agree_%"] for k, v in res["per_cpl_class"].items()}}
cls_rows = [r for r in rows if r[3] != "none"]
per = {}
for _, _, cc, mc, _ in cls_rows:
    good = {"cloud": {"cold_top", "veil"}, "aerosol": {"smoke", "fire"}, "clear": {"clear"}}[cc]
    per.setdefault(cc, [0, 0]); per[cc][0] += mc in good; per[cc][1] += 1
out["cpl_classified_columns"] = {"n_columns": sum(n for _, n in per.values()),
                                 "agree_%": round(100 * sum(a for a, _ in per.values()) / max(1, sum(n for _, n in per.values())), 1),
                                 "balanced_agree_%": round(float(np.mean([100 * a / n for a, n in per.values()])), 1) if per else None,
                                 "per_class": {k: round(100 * a / n, 1) for k, (a, n) in per.items()}}
out["cpl_tracks_covered"] = sorted({r[0] for r in rows})
out["cpl_top_share_%"] = {k: round(100 * float(np.mean([C.cpl_class(int(x)) == k for x in c["top"]])), 1) for k in ("cloud", "aerosol", "clear")}
out["cpl_aerosol_top_above_8km_%"] = round(100 * float(np.mean(c["topalt"][np.isin(c["top"], list(C.AEROSOL))] > 8)), 1) if np.isin(c["top"], list(C.AEROSOL)).any() else None
t1064, bs, alt = CS.decode(); j = np.clip(np.searchsorted(t1064, c["time"]), 0, len(t1064) - 1); st = np.full(len(c["time"]), np.nan)
for k in range(len(st)):
    if c["top"][k] < 2 or not np.isfinite(c["topalt"][k]): continue
    v = bs[(alt <= c["topalt"][k] + 0.1) & (alt >= c["topalt"][k] - 0.6), j[k]]; v = v[np.isfinite(v)]
    if v.size: st[k] = np.percentile(v, 90)
cc = dict(c); top = c["top"].copy(); top[(top >= 2) & ~(st >= 0.003)] = 1; cc["top"] = top
r2, _ = C.score(get, trk=trk, c=cc)
out["cpl_faint_filter_0.003"] = {"n_columns": r2["n_columns"], "agree_%": r2["agree_%"], "balanced_agree_%": r2["balanced_agree_%"],
                                 "per_class": {k: v["agree_%"] for k, v in r2["per_cpl_class"].items()}}
# --- GOES
got = {}
for t, mid in mids.items():
    got[t] = {"mid": mid.isoformat()}
    for prod in ["ABI-L2-ADPC", "ABI-L2-ACMC", "ABI-L2-FDCC", "ABI-L2-ACHAC"]:
        key, size = G.nearest(prod, mid); d = os.path.join(G.OUT, prod); os.makedirs(d, exist_ok=True); fn = os.path.join(d, os.path.basename(key))
        if not os.path.exists(fn) or os.path.getsize(fn) != size: urllib.request.urlretrieve(f"{G.BUCKET}/{key}", fn)
        got[t][prod] = {"file": os.path.relpath(fn, G.ROOT).replace("\\", "/"), "dt_s": round((G.start_time(key) - mid).total_seconds())}
json.dump(got, open(f"{MAPS}/goes18_files.json", "w"), indent=1)
gres = {t: R.score_track(t, {k: v for k, v in info.items() if k.startswith("ABI") and k != "ABI-L2-ACHAC"})[0] for t, info in got.items()}
out["goes"] = R.summarize(gres); out["goes_per_track"] = gres
out["acha"] = A.score(A.maps_from(MAPS), got)
json.dump(out, open(f"{MAPS}/referees.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "goes_per_track"}, indent=1))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
col = {"cloud": "#1e5aff", "aerosol": "#d9a400", "clear": "#2e9e3c"}
mcol = {"cold_top": "#33ddff", "veil": "#ffee55", "smoke": "#d9b26f", "clear": "#2e9e3c", "fire": "#ff2222", "none": "#222"}
t0 = min(b for b, _ in trk.values()); fig, ax = plt.subplots(2, 1, figsize=(22, 6), sharex=True)
for r in rows:
    x = (r[1] - t0) / 60; ax[0].bar(x, 1, width=0.06, color=col[r[2]]); ax[1].bar(x, 1, width=0.06, color=mcol[r[3]])
ax[0].set_title("CPL lidar, top layer at nadir (blue cloud, gold aerosol/smoke, green clear)")
ax[1].set_title(f"Model, frozen (cyan cold top, yellow veil, tan smoke, green clear, red fire, black not classified). "
                f"agreement {out['cpl_all_columns']['agree_%']}% all / {out['cpl_classified_columns']['agree_%']}% classified")
for a in ax: a.set_yticks([])
ax[1].set_xlabel("minutes after the first track starts"); plt.tight_layout(); plt.savefig(f"{MAPS}/cpl_vs_master.png", dpi=60)
