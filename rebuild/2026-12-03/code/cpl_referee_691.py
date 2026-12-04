"""CPL lidar referee for the ONE-TIME 26-691-00 test run (8 Sep 2026). Same decoder and same scoring as
code/cpl_referee.py and code/cpl_strength.py; only the image, the panel times and the tracks differ.

Public quicklooks (https://s-lidar00.ecn.uiowa.edu/CPL/INSPYRE-26/inspyre26_09_08_26.htm), saved in data/cpl_0908/:
  imgsum_266018_08sep26_ftype.png, imgsum_266018_08sep26_1064.png (same pixel layout as the 11 Aug images, checked).
  Panel 1 22:22:43-23:41:55, panel 2 23:41:59-01:01:10 UTC (axis end labels). CPL covers MASTER tracks 1-7 only.
Every track is unseen (nothing was tuned on this flight), so the whole score is a hidden test.
Writes out/f691/cpl/: curtain.npz, cpl_score.json, strength_score.json, cpl_vs_master.png.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import datetime as dt, glob, json, os
import numpy as np
from pyhdf import SD
import cpl_referee as C
import cpl_strength as CS

OUT = "out/f691/cpl"; os.makedirs(OUT, exist_ok=True)
C.OUT = OUT
C.IMG = "data/cpl_0908/imgsum_266018_08sep26_ftype.png"
C.PANELS = [((180, 612), "2026-09-08 22:22:43", "2026-09-08 23:41:55"), ((901, 1334), "2026-09-08 23:41:59", "2026-09-09 01:01:10")]
CS.IMG = "data/cpl_0908/imgsum_266018_08sep26_1064.png"
CS.PANELS = [((163, 599), "2026-09-08 22:22:43", "2026-09-08 23:41:55"), ((766, 1202), "2026-09-08 23:41:59", "2026-09-09 01:01:10")]

def tracks():
    out = {}
    for f in sorted(glob.glob("l1b_691/MASTERL1B_2669100_*.hdf")):
        a = SD.SD(f).attributes(); t = os.path.basename(f).split("_")[2]
        p = lambda s: dt.datetime.strptime(s, "%Y%m%d %H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()
        out[t] = (p(a["begin_date"]), p(a["end_date"]))
    return out

if __name__ == "__main__":
    c = C.decode(); trk = tracks(); get = lambda t: np.load(f"out/f691/t{t}_classes.npz")["classes"]
    res, rows = C.score(get, trk=trk, c=c)
    res["tracks_covered"] = sorted({r[0] for r in rows})
    res["cpl_top_class_share_%"] = {k: round(100 * float(np.mean([C.cpl_class(int(x)) == k for x in c["top"]])), 1) for k in ("cloud", "aerosol", "clear")}
    res["aerosol_top_above_8km_%"] = round(100 * float(np.mean(c["topalt"][np.isin(c["top"], list(C.AEROSOL))] > 8)), 1)
    json.dump(res, open(f"{OUT}/cpl_score.json", "w"), indent=1); print(json.dumps(res, indent=1), flush=True)
    # same faint-layer filter as on 26-681-00
    t1064, bs, alt = CS.decode()
    j = np.clip(np.searchsorted(t1064, c["time"]), 0, len(t1064) - 1); strength = np.full(len(c["time"]), np.nan)
    for k in range(len(strength)):
        if c["top"][k] < 2 or not np.isfinite(c["topalt"][k]): continue
        v = bs[(alt <= c["topalt"][k] + 0.1) & (alt >= c["topalt"][k] - 0.6), j[k]]; v = v[np.isfinite(v)]
        if v.size: strength[k] = np.percentile(v, 90)
    sres = {}
    for thr in (0.0, 0.003):
        cc = dict(c); top = c["top"].copy(); top[(top >= 2) & ~(strength >= thr)] = 1; cc["top"] = top
        r, _ = C.score(get, trk=trk, c=cc)
        sres[f"min_strength_{thr}"] = {"n": r["n_columns"], "agree_%": r["agree_%"], "balanced_%": r["balanced_agree_%"],
                                       "per_class": {k: v["agree_%"] for k, v in r["per_cpl_class"].items()}}
    json.dump(sres, open(f"{OUT}/strength_score.json", "w"), indent=1); print(json.dumps(sres), flush=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"cloud": "#1e5aff", "aerosol": "#d9a400", "clear": "#2e9e3c"}
    mcol = {"cold_top": "#33ddff", "veil": "#ffee55", "smoke": "#d9b26f", "clear": "#2e9e3c", "fire": "#ff2222", "none": "#888"}
    t0 = C.T("2026-09-08 22:15:00"); fig, ax = plt.subplots(2, 1, figsize=(22, 6), sharex=True)
    for r in rows:
        x = (r[1] - t0) / 60; ax[0].bar(x, 1, width=0.06, color=col[r[2]]); ax[1].bar(x, 1, width=0.06, color=mcol[r[3]])
    ax[0].set_title("26-691-00: CPL lidar, top layer at nadir (blue cloud, gold aerosol/smoke, green clear)")
    ax[1].set_title(f"Shipped model, frozen (cyan cold top, yellow veil, tan smoke, green clear, red fire). "
                    f"agreement {res['agree_%']}% (balanced {res['balanced_agree_%']}%)")
    for a in ax: a.set_yticks([])
    ax[1].set_xlabel("minutes after 22:15 UTC"); plt.tight_layout(); plt.savefig(f"{OUT}/cpl_vs_master.png", dpi=60)
