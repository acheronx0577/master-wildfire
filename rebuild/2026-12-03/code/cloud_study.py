"""Thin cloud over smoke: what does MASTER see where the CPL lidar says cloud is on top? (Hades 2026-12-04: "Yes, start it")

The lidar says cloud is on top in about 1000 nadir columns; the model calls about 70 % of them smoke. This study:
  1. For every CPL column inside a pass: MASTER nadir window (lines the column spans x 7 centre pixels), mean of all
     50 bands plus a few physics combinations; CPL top class and top altitude; the champion model's class.
  2. On EVEN passes only: which single signals, and which depth-2 tree, separate 'cloud on top' from 'aerosol on top'?
  3. On ODD passes (hidden): how well does that rule hold up?
Writes out/cloudstudy/columns.csv, out/cloudstudy/study.json, out/cloudstudy/signals.png.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import glob, json, os
import numpy as np
import selflearn as S
import cpl_referee as C

OUT = "out/cloudstudy"; os.makedirs(OUT, exist_ok=True)
LAM = [0.462, 0.5, 0.542, 0.58, 0.652, 0.71, 0.75, 0.8, 0.866, 0.906, 0.946, 1.602, 1.66, 1.714, 1.77, 1.818, 1.876, 1.928,
       1.976, 2.078, 2.16, 2.21, 2.26, 2.34, 2.388, 4.065, 3.29, 3.455, 3.605, 3.755, 3.91, 4.065, 4.241, 4.375, 4.515, 4.675,
       4.825, 4.975, 5.105, 5.26, 7.82, 8.25, 8.65, 9.07, 9.71, 10.12, 10.6, 11.22, 12.09, 12.87]
CHAMP = "out/instloop/iter01/finals.npz"

def derived(b):
    eps = 1e-4
    return {"btd_11_12": b[47] - b[48], "btd_86_11": b[42] - b[47], "btd_78_11": b[40] - b[47], "btd_39_11": b[30] - b[47],
            "r188": b[16], "r193": b[17], "r188_over_r065": b[16] / (b[4] + eps), "r160_over_r065": b[11] / (b[4] + eps),
            "r216_over_r065": b[20] / (b[4] + eps), "blue_excess": S.blue_excess(b), "bt11": b[47]}

if __name__ == "__main__":
    c = dict(np.load(f"{C.OUT}/curtain.npz")); trk = C.tracks(); dtc = np.median(np.diff(c["time"]))
    with np.load(CHAMP) as z: champ = {k[1:]: z[k] for k in z.files}
    rows = []
    for t, (b0, e) in sorted(trk.items()):
        m = (c["time"] >= b0) & (c["time"] <= e)
        if not m.any(): continue
        b, *_ = S.load(glob.glob(f"l1b/*_{t}_*.hdf")[0]); D = derived(b); L, P = b.shape[1:]; mid = P // 2
        for k in np.flatnonzero(m):
            cc = C.cpl_class(int(c["top"][k]))
            if cc == "other": continue
            i0 = max(int((c["time"][k] - dtc / 2 - b0) / (e - b0) * (L - 1)), 0); i1 = min(int((c["time"][k] + dtc / 2 - b0) / (e - b0) * (L - 1)) + 1, L)
            if i1 <= i0: continue
            sl = (slice(i0, i1), slice(mid - 3, mid + 4))
            r = {"track": t, "parity": "even" if int(t) % 2 == 0 else "odd", "time": float(c["time"][k]), "cpl": cc,
                 "cpl_code": int(c["top"][k]), "top_km": float(c["topalt"][k]),
                 "model": C.master_class(np.bincount(champ[t][sl].ravel(), minlength=8).argmax())}
            for j in range(50): r[f"b{j:02d}"] = float(np.nanmean(b[j][sl]))
            for n, a in D.items(): r[n] = float(np.nanmean(a[sl]))
            rows.append(r)
        print(t, "columns", sum(1 for r in rows if r["track"] == t), flush=True)
    keys = list(rows[0])
    with open(f"{OUT}/columns.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows: f.write(",".join(str(r[k]) for k in keys) + "\n")
    print("rows", len(rows))
