"""Lidar thin-layer filter (2026-12-04): how strong is the top layer the lidar reports, and does the score change if
layers too faint for a passive imager are left out?

Reads the public CPL 1064 nm attenuated-backscatter quicklook (same flight, same page as the feature-type image):
repo/handoff/2026-12-03/figures/tomography_cpl/imgsum_266008_11aug26_1064.png
  * layout measured from the image: plot interiors x 114..2610, rows 163..599 (panel 1) and 766..1202 (panel 2), 0-20 km;
    panel 1 20:20:06-22:47:26, panel 2 22:47:27-01:14:46 UTC (axis end labels).
  * colour bar at x = 2648, rows 163..599, linear 0.010 (top) .. 0 sr-1 km-1; white inside the plot = saturated (> 0.010).
For every feature-type column (out/cpl/curtain.npz) with a top layer: the 90th percentile of 1064 backscatter within
the top 0.6 km of that layer (top altitude from the feature-type image, matched by time).
The registration between the two images is checked by the best time shift of layer-top heights.
Then the CPL score of the shipped maps is recomputed keeping only clear columns and columns whose top layer is at
least as strong as each threshold. Writes out/cpl/strength.npz, out/cpl/strength_score.json, out/cpl/strength.png.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import json
import numpy as np
from PIL import Image
import cpl_referee as C

IMG = "repo/handoff/2026-12-03/figures/tomography_cpl/imgsum_266008_11aug26_1064.png"
X0, X1 = 114, 2610
PANELS = [((163, 599), "2026-08-11 20:20:06", "2026-08-11 22:47:26"), ((766, 1202), "2026-08-11 22:47:27", "2026-08-12 01:14:46")]
SAT = 0.012                                                       # value given to saturated (white) pixels

def decode():
    im = np.asarray(Image.open(IMG).convert("RGB")).astype(int)
    bar = im[164:599, 2648]; vals = np.linspace(0.010, 0.0, len(bar))
    times, prof = [], []
    for (r0, r1), ta, tb in PANELS:
        sub = im[r0 + 1:r1, X0 + 1:X1]
        v = np.empty(sub.shape[:2]); dmin = np.empty(sub.shape[:2])
        for c0 in range(0, sub.shape[1], 100):                       # chunked: the full broadcast needs ~10 GB
            d = np.abs(sub[:, c0:c0 + 100, None, :] - bar[None, None]).sum(-1)
            v[:, c0:c0 + 100] = vals[d.argmin(-1)]; dmin[:, c0:c0 + 100] = d.min(-1)
        v[dmin > 60] = np.nan
        v[(sub.sum(-1) > 740)] = SAT                                # white = saturated
        v[(sub.sum(-1) < 25)] = np.nan                              # black = no data
        prof.append(v); n = sub.shape[1]
        times += list(C.T(ta) + (np.arange(n) + 0.5) / n * (C.T(tb) - C.T(ta)))
    alt = 20 * (599 - np.arange(164, 599)) / (599 - 163)             # km, rows of panel 1 (panel 2 same height)
    return np.array(times), np.concatenate(prof, 1), alt

if __name__ == "__main__":
    t1064, bs, alt = decode()
    c = dict(np.load(f"{C.OUT}/curtain.npz"))
    # registration: layer-top height from 1064 (highest row > 0.004) vs feature-type top, best time shift
    top1064 = np.array([alt[np.flatnonzero(np.nan_to_num(bs[:, j]) > 0.004)[0]] if (np.nan_to_num(bs[:, j]) > 0.004).any() else np.nan for j in range(bs.shape[1])])
    best = []
    for sh in np.arange(-60, 61, 5):
        a = np.interp(c["time"], t1064 + sh, top1064); m = np.isfinite(a) & np.isfinite(c["topalt"])
        best.append((np.corrcoef(a[m], c["topalt"][m])[0, 1], sh))
    best.sort(reverse=True); print("registration: best shift %+d s (corr %.3f); at 0 s corr %.3f" % (best[0][1], best[0][0], [b for b in best if b[1] == 0][0][0]))
    # strength of the top layer per feature-type column
    j = np.clip(np.searchsorted(t1064, c["time"]), 0, len(t1064) - 1)
    strength = np.full(len(c["time"]), np.nan)
    for k in range(len(strength)):
        if c["top"][k] < 2 or not np.isfinite(c["topalt"][k]): continue
        rows = (alt <= c["topalt"][k] + 0.1) & (alt >= c["topalt"][k] - 0.6)
        v = bs[rows, j[k]]; v = v[np.isfinite(v)]
        if v.size: strength[k] = np.percentile(v, 90)
    np.savez_compressed(f"{C.OUT}/strength.npz", time=c["time"], strength=strength)
    get = lambda t: np.load(f"out/final/t{t}_classes.npz")["classes"]
    res = {"registration_best_shift_s": int(best[0][1]), "registration_corr": round(float(best[0][0]), 3)}
    for cls, codes in (("cloud", C.CLOUD), ("aerosol", C.AEROSOL)):
        s = strength[np.isin(c["top"], list(codes))]; res[f"{cls}_strength_quartiles"] = [round(float(x), 4) for x in np.nanpercentile(s, [10, 25, 50, 75, 90])]
    for thr in (0.0, 0.002, 0.003, 0.004, 0.006):
        cc = dict(c); top = c["top"].copy(); top[(top >= 2) & ~(strength >= thr)] = 1   # 1 = 'other', skipped by score
        cc["top"] = top; r, _ = C.score(get, c=cc)
        res[f"min_strength_{thr}"] = {"n": r["n_columns"], "agree_%": r["agree_%"], "balanced_%": r["balanced_agree_%"],
                                      "per_class": {k: v["agree_%"] for k, v in r["per_cpl_class"].items()},
                                      "n_per_class": {k: v["n"] for k, v in r["per_cpl_class"].items()}}
        print(thr, res[f"min_strength_{thr}"], flush=True)
    json.dump(res, open(f"{C.OUT}/strength_score.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("min_")}))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    th = [0.0, 0.002, 0.003, 0.004, 0.006]
    for k, col in (("cloud", "#1e5aff"), ("aerosol", "#d9a400"), ("clear", "#2e9e3c")):
        ax.plot(th, [res[f"min_strength_{t}"]["per_class"].get(k, np.nan) for t in th], "o-", color=col, label=f"lidar {k} on top")
    ax.plot(th, [res[f"min_strength_{t}"]["balanced_%"] for t in th], "k^--", label="balanced")
    ax.set_xlabel("columns kept only if the lidar's top layer is at least this strong (1064 nm, sr-1 km-1)")
    ax.set_ylabel("% agreement with the model"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("Does the score rise when layers too faint for MASTER are left out?")
    plt.tight_layout(); plt.savefig(f"{C.OUT}/strength.png", dpi=80)
