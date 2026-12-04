"""Is the new model better than SIT-FUSE? Same referee for both: the CPL lidar (Hades 2026-12-04).

SIT-FUSE outputs numbered clusters, not classes (pretrained FIREX-AQ heads, so ids mean the same on every track;
code/encode_track.py -> out/sitfuse/tNN_clusters.npz). To compare, its clusters must be named. SIT-FUSE gets the
most generous naming possible: each cluster is named by the CPL lidar itself, i.e. the majority lidar class
(cloud / aerosol / clear on top) over the EVEN-pass columns where that cluster is the majority at nadir.
(Fine cluster = parent*100 + child; if a fine cluster never appears on even passes, its parent's name is used, then
the overall majority.) Both are then scored on the ODD passes, which neither the naming nor the loop ever used.
Our model is scored on exactly the same odd-pass columns with the same nadir windows (cpl_referee).
Writes out/sitfuse_compare/compare.json and compare.png.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import json, os
from collections import Counter
import numpy as np
import cpl_referee as C

OUT = "out/sitfuse_compare"; os.makedirs(OUT, exist_ok=True)
CLS = ("cloud", "aerosol", "clear")

def columns():
    """Per CPL column inside a pass: track, parity, CPL class, SIT-FUSE fine/parent majority, model class."""
    c = dict(np.load(f"{C.OUT}/curtain.npz")); trk = C.tracks(); dtc = np.median(np.diff(c["time"])); rows = []
    for t, (b0, e) in sorted(trk.items()):
        m = (c["time"] >= b0) & (c["time"] <= e)
        if not m.any(): continue
        with np.load(f"out/sitfuse/t{t}_clusters.npz") as z: par, chi = z["parent"].astype(int), z["child"].astype(int)
        with np.load(f"out/final/t{t}_classes.npz") as z: fin = z["classes"]
        heir = np.where(chi >= 0, par * 100 + chi, par * 100 + 99)
        L, P = fin.shape; mid = P // 2
        for k in np.flatnonzero(m):
            cc = C.cpl_class(int(c["top"][k]))
            if cc not in CLS: continue
            i0 = max(int((c["time"][k] - dtc / 2 - b0) / (e - b0) * (L - 1)), 0); i1 = min(int((c["time"][k] + dtc / 2 - b0) / (e - b0) * (L - 1)) + 1, L)
            if i1 <= i0: continue
            sl = (slice(i0, i1), slice(mid - 3, mid + 4))
            h = heir[sl].ravel(); p = par[sl].ravel(); ok = p >= 0
            if not ok.any(): continue
            rows.append({"track": t, "odd": int(t) % 2 == 1, "cpl": cc,
                         "fine": Counter(h[ok].tolist()).most_common(1)[0][0], "parent": Counter(p[ok].tolist()).most_common(1)[0][0],
                         "model": C.master_class(np.bincount(fin[sl].ravel(), minlength=8).argmax())})
    return rows

def score(pairs):
    per = {}
    for cc, ok in pairs: per.setdefault(cc, [0, 0]); per[cc][0] += ok; per[cc][1] += 1
    pc = {cc: round(100 * a / n, 1) for cc, (a, n) in per.items()}
    return {"n": sum(n for _, n in per.values()), "agree_%": round(100 * sum(a for a, _ in per.values()) / max(1, sum(n for _, n in per.values())), 1),
            "balanced_%": round(float(np.mean(list(pc.values()))), 1), "per_class_%": pc}

if __name__ == "__main__":
    rows = columns(); ev = [r for r in rows if not r["odd"]]; od = [r for r in rows if r["odd"]]
    name_f = {k: Counter(r["cpl"] for r in ev if r["fine"] == k).most_common(1)[0][0] for k in {r["fine"] for r in ev}}
    name_p = {k: Counter(r["cpl"] for r in ev if r["parent"] == k).most_common(1)[0][0] for k in {r["parent"] for r in ev}}
    overall = Counter(r["cpl"] for r in ev).most_common(1)[0][0]
    sf = lambda r: name_f.get(r["fine"], name_p.get(r["parent"], overall))
    good = {"cloud": {"cold_top", "veil"}, "aerosol": {"smoke", "fire"}, "clear": {"clear"}}
    res = {"columns_even_for_naming": len(ev), "columns_odd_scored": len(od),
           "sitfuse_fine_clusters_named": len(name_f), "odd_columns_with_unnamed_fine_cluster": sum(r["fine"] not in name_f for r in od),
           "SITFUSE_lidar_named_odd": score([(r["cpl"], sf(r) == r["cpl"]) for r in od]),
           "SITFUSE_lidar_named_even_(in-sample, optimistic)": score([(r["cpl"], sf(r) == r["cpl"]) for r in ev]),
           "MODEL_odd": score([(r["cpl"], r["model"] in good[r["cpl"]]) for r in od]),
           "MODEL_even": score([(r["cpl"], r["model"] in good[r["cpl"]]) for r in ev])}
    json.dump(res, open(f"{OUT}/compare.json", "w", encoding="utf-8"), indent=1); print(json.dumps(res, indent=1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cats = ["cloud", "aerosol", "clear"]; i = np.arange(4)
    a = [res["SITFUSE_lidar_named_odd"]["per_class_%"].get(k, 0) for k in cats] + [res["SITFUSE_lidar_named_odd"]["balanced_%"]]
    b = [res["MODEL_odd"]["per_class_%"].get(k, 0) for k in cats] + [res["MODEL_odd"]["balanced_%"]]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(i - .2, a, .4, color="#8e7cc3", label="SIT-FUSE (clusters named by the lidar itself)"); ax.bar(i + .2, b, .4, color="#2e9e3c", label="our model")
    for k in i: ax.text(k - .2, a[k] + 1, f"{a[k]:.0f}", ha="center"); ax.text(k + .2, b[k] + 1, f"{b[k]:.0f}", ha="center")
    ax.set_xticks(i, ["thin cloud on top", "smoke on top", "clear", "balanced"]); ax.set_ylim(0, 105)
    ax.set_ylabel("% agreement with CPL lidar, hidden (odd) passes"); ax.legend(loc="upper left")
    ax.set_title(f"SIT-FUSE vs our model on the same {len(od)} lidar columns (odd passes)")
    plt.tight_layout(); plt.savefig(f"{OUT}/compare.png", dpi=80)
