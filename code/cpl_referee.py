"""Independent referee from the CPL lidar (ER-2, same flight as MASTER, 11 Aug 2026).

The processed CPL data are not public. Only the quicklook image of the 'Feature Type' curtain is:
repo/handoff/2026-12-03/figures/tomography_cpl/imgsum_266008_11aug26_ftype.png
(https://s-lidar00.ecn.uiowa.edu/CPL/INSPYRE-26/inspyre26_08_11_26.htm).
This script reads that image:
  * layout, measured from the image: two panels, x 114..2614 px; rows 180..612 (panel 1) and 901..1334 (panel 2),
    altitude 0-20 km.
    Panel 1 runs 20:20:07-22:47:24 UTC and panel 2 22:47:29-01:14:45 UTC, linear in x as the axis labels show.
  * colours: the colour-bar swatches (classes 13..0). Black (class 1, 'unknown') is skipped because the ground line
    is also black.
For every image column it records the TOPMOST layer (what MASTER sees from above) and whether smoke or cloud occurs
anywhere in the profile.
Resolution: about 3.5 s per image column (about 0.7 km of flight), so it is a coarse nadir referee.

It then matches each column to MASTER's nadir pixels by time. The time of a scan line is interpolated linearly between
the granule's begin_date and end_date. The time matching is checked against the lat/lon printed on the CPL axis.
Outputs: out/cpl/curtain.npz, out/cpl/cpl_score.json and out/cpl/cpl_vs_master.png.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import datetime as dt, glob, json, os
import numpy as np
from PIL import Image
from pyhdf import SD

OUT = "out/cpl"; os.makedirs(OUT, exist_ok=True)
IMG = "repo/handoff/2026-12-03/figures/tomography_cpl/imgsum_266008_11aug26_ftype.png"
PAL = {13: (220, 0, 0), 12: (255, 69, 0), 11: (255, 201, 0), 10: (212, 247, 0), 9: (0, 255, 0), 8: (0, 204, 0), 7: (0, 154, 0),
       6: (0, 170, 152), 5: (0, 152, 221), 4: (0, 56, 221), 3: (3, 0, 170), 2: (127, 0, 144), 0: (139, 69, 19)}
CLOUD = {2, 3, 4}; AEROSOL = {5, 6, 7, 8, 9, 10, 11, 12, 13}
X0, X1 = 114, 2614
PANELS = [((180, 612), "2026-08-11 20:20:07", "2026-08-11 22:47:24"), ((901, 1334), "2026-08-11 22:47:29", "2026-08-12 01:14:45")]
TICKS = [("2026-08-11 20:44:37", 45.5047, -112.3976), ("2026-08-11 21:09:22", 45.4594, -113.3991),
         ("2026-08-11 21:33:54", 45.3495, -113.8173), ("2026-08-11 21:58:24", 45.4823, -112.9612),
         ("2026-08-11 22:22:53", 45.4949, -111.9519), ("2026-08-11 23:11:57", 45.4526, -113.5369),
         ("2026-08-11 23:36:30", 45.3257, -113.5718), ("2026-08-12 00:01:02", 45.4271, -113.6412),
         ("2026-08-12 00:25:38", 45.4068, -113.2770), ("2026-08-12 00:50:10", 45.5607, -112.7306)]
T = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()

def decode():
    im = np.asarray(Image.open(IMG).convert("RGB")).astype(int)
    keys = np.array(list(PAL)); cols = np.array([PAL[k] for k in keys])
    times, top, topalt, anysmoke, anycloud = [], [], [], [], []
    for (r0, r1), ta, tb in PANELS:
        sub = im[r0 + 1:r1, X0 + 1:X1]                                       # inside the frame
        d = np.abs(sub[..., None, :] - cols[None, None]).sum(-1)              # (rows, cols, classes)
        cls = np.where(d.min(-1) < 40, keys[d.argmin(-1)], -1)               # -1 = white/black/other
        cls[cls == 0] = -1                                                    # 'earth' is not a layer
        alt = 20 * (r1 - (np.arange(r0 + 1, r1))) / (r1 - r0)                 # km per row
        for j in range(cls.shape[1]):
            c = cls[:, j]; hit = np.flatnonzero(c >= 2)
            top.append(int(c[hit[0]]) if len(hit) else 0); topalt.append(float(alt[hit[0]]) if len(hit) else np.nan)
            anysmoke.append(bool(np.isin(c, list(AEROSOL)).any())); anycloud.append(bool(np.isin(c, list(CLOUD)).any()))
        n = cls.shape[1]; times += list(T(ta) + (np.arange(n) + 0.5) / n * (T(tb) - T(ta)))
    c = dict(time=np.array(times), top=np.array(top), topalt=np.array(topalt), smoke=np.array(anysmoke), cloud=np.array(anycloud))
    np.savez_compressed(f"{OUT}/curtain.npz", **c); return c

def tracks():
    out = {}
    for f in sorted(glob.glob("l1b/MASTERL1B_2668100_*.hdf")):
        a = SD.SD(f).attributes(); t = os.path.basename(f).split("_")[2]
        p = lambda s: dt.datetime.strptime(s, "%Y%m%d %H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()
        out[t] = (p(a["begin_date"]), p(a["end_date"]))
    return out

def master_class(c):
    """Map MASTER final codes to the coarse classes CPL can judge."""
    return {1: "fire", 2: "veil", 3: "smoke", 4: "clear", 5: "clear", 6: "cold_top", 7: "cold_top"}.get(int(c), "none")

def cpl_class(top):
    return "cloud" if top in CLOUD else "aerosol" if top in AEROSOL else "clear" if top == 0 else "other"

if __name__ == "__main__":
    c = decode(); trk = tracks()
    print(f"decoded {len(c['time'])} CPL columns, {np.mean(c['top'] > 0) * 100:.0f}% with a layer", flush=True)
    # time check: CPL axis lat/lon vs MASTER nadir geolocation at the same time
    checks = []
    for ts, la, lo in TICKS:
        tt = T(ts)
        for t, (b, e) in trk.items():
            if b <= tt <= e:
                d = np.load(f"out/final/t{t}_classes.npz"); L, P = d["classes"].shape
                i = int(round((tt - b) / (e - b) * (L - 1)))
                # nearest swath pixel to the CPL position on that line, and its offset from the centre column
                dd = np.hypot(d["lat"][i] - la, (d["lon"][i] - lo) * np.cos(np.radians(la)))
                j = int(np.nanargmin(dd)); checks.append({"tick": ts, "track": t, "line": i, "nearest_px": j,
                                                          "dist_km": round(float(dd[j]) * 111.3, 2)})
    print("time/position check:", checks, flush=True)
    json.dump(checks, open(f"{OUT}/time_check.json", "w"), indent=1)

def score(get_final, trk=None, c=None, half_px=3):
    """Confusion between CPL top layer and MASTER classes at nadir, for every CPL column inside a MASTER pass.
    get_final(t) -> final class map of track t. MASTER window: the lines spanned by the CPL column x 7 centre pixels;
    majority class. Returns dict with confusion, per-CPL-class agreement and overall agreement."""
    c = c or dict(np.load(f"{OUT}/curtain.npz")); trk = trk or tracks()
    dtc = np.median(np.diff(c["time"]))
    conf, rows = {}, []
    for t, (b, e) in trk.items():
        m = (c["time"] >= b) & (c["time"] <= e)
        if not m.any(): continue
        fin = get_final(t); L, P = fin.shape; mid = P // 2
        for k in np.flatnonzero(m):
            i0 = int((c["time"][k] - dtc / 2 - b) / (e - b) * (L - 1)); i1 = int((c["time"][k] + dtc / 2 - b) / (e - b) * (L - 1)) + 1
            win = fin[max(i0, 0):min(i1, L), mid - half_px:mid + half_px + 1].ravel()
            if not win.size: continue
            mc = master_class(np.bincount(win, minlength=8).argmax()); cc = cpl_class(int(c["top"][k]))
            if cc == "other": continue
            conf.setdefault(cc, {}); conf[cc][mc] = conf[cc].get(mc, 0) + 1
            rows.append((t, float(c["time"][k]), cc, mc, float(c["topalt"][k])))
    # agreement rules (physics, not policy): cloud on top -> MASTER cold top or veil; aerosol on top -> smoke (or fire);
    # clear -> clear ground. Column-vs-detached and 'column counts as smoke' are Hades's policy, so CPL cannot judge them.
    good = {"cloud": {"cold_top", "veil"}, "aerosol": {"smoke", "fire"}, "clear": {"clear"}}
    per = {cc: {"n": sum(v.values()), "agree_%": round(100 * sum(n for mc, n in v.items() if mc in good[cc]) / max(sum(v.values()), 1), 1)}
           for cc, v in conf.items()}
    tot = sum(p["n"] for p in per.values()); ok = sum(sum(n for mc, n in conf[cc].items() if mc in good[cc]) for cc in conf)
    balanced = round(float(np.mean([p["agree_%"] for p in per.values()])), 1)
    return {"n_columns": tot, "agree_%": round(100 * ok / max(tot, 1), 1), "balanced_agree_%": balanced, "per_cpl_class": per,
            "confusion": conf}, rows

if __name__ == "__main__":
    res, rows = score(lambda t: np.load(f"out/final/t{t}_classes.npz")["classes"])
    json.dump(res, open(f"{OUT}/cpl_score.json", "w"), indent=1); print(json.dumps(res, indent=1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"cloud": "#1e5aff", "aerosol": "#d9a400", "clear": "#2e9e3c"}
    mcol = {"cold_top": "#33ddff", "veil": "#ffee55", "smoke": "#d9b26f", "clear": "#2e9e3c", "fire": "#ff2222", "none": "#888"}
    fig, ax = plt.subplots(2, 1, figsize=(22, 6), sharex=True)
    for r in rows:
        x = (r[1] - T("2026-08-11 20:30:00")) / 60
        ax[0].bar(x, 1, width=0.06, color=col[r[2]]); ax[1].bar(x, 1, width=0.06, color=mcol[r[3]])
    ax[0].set_title("CPL lidar, top layer at nadir (blue cloud, gold aerosol/smoke, green clear)")
    ax[1].set_title(f"MASTER model at nadir (cyan cold top, yellow veil, tan smoke, green clear, red fire). "
                    f"agreement {res['agree_%']}% (balanced over CPL classes {res['balanced_agree_%']}%)")
    for a in ax: a.set_yticks([])
    ax[1].set_xlabel("minutes after 20:30 UTC"); plt.tight_layout(); plt.savefig(f"{OUT}/cpl_vs_master.png", dpi=60)
