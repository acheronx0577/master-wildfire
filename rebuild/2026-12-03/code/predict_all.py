"""Apply the final self-learned model (out/selflearn/model.pkl, written by code/selflearn.py) to every track of 26-681-00.

Outputs per track: out/final/tNN_classes.npz  (classes uint8, conf float16, lat, lon on the raw swath grid)
  class codes: 2 VEIL(unsure/probable cloud), 3 SMOKE, 4 LAND, 5 WATER, 6 COLUMN SMOKE (fire-connected), 7 DETACHED CLOUD
  1 FIRE (INTERIM physics hot-pixel mask, selflearn.fire_mask; NOT the official v0 product, Hades 2026-12-03)
Plus out/final/flight_contact_sheet.png and out/final/summary.json.
Tracks 05/09/13/18 were held out from training; the rest are in-sample (marked in the summary).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures  # archive pictures before overwriting (Hades: lose none)
import glob, json, os, pickle, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, os.path.dirname(__file__))
import selflearn as S

os.makedirs("out/final", exist_ok=True)
model = pickle.load(open("out/selflearn/model.pkl", "rb"))     # our own model file from this run
files = sorted(glob.glob("l1b/MASTERL1B_2668100_*.hdf"))
cm = ListedColormap(["#000", "#ff2222", "#ffee55", "#d9b26f", "#2e9e3c", "#1e5aff", "#ff9900", "#33ddff"])
summ, thumbs = {}, []
for f in files:
    t = os.path.basename(f).split("_")[2]
    b, mu, lat, lon = S.load(f); F = S.features(b, mu); lab, hot = S.autolabel(b)
    prob = S.predict(model, F, b); pred = S.despeckle(model.classes_[prob.argmax(-1)].astype(np.uint8), prob, model.classes_)
    pred = S.plume_guard(pred, prob, model.classes_, lab, b)
    fin = S.apply_rule(pred, hot); conf = prob.max(-1)
    fin[S.fire_mask(b)] = 1                                  # interim fire overrides all classes
    fin[S.out_of_domain(mu)] = 0                             # sun lower than in training: not classified (2026-12-04)
    np.savez_compressed(f"out/final/t{t}_classes.npz", classes=fin, conf=conf.astype(np.float16), lat=lat, lon=lon)
    summ[t] = {"held_out": t in S.HELD,
               "share_%": {n: round(100 * float((fin == k).mean()), 2) for k, n in
                           [(1, "fire_interim"), (6, "column_smoke"), (7, "detached_cloud"), (2, "veil"), (3, "smoke"), (4, "land"), (5, "water")]},
               "low_conf_%": round(100 * float((conf < 0.6).mean()), 2)}
    rgb = np.dstack([np.clip(b[i] / np.percentile(b[i], 98), 0, 1) for i in (4, 2, 0)]) ** 0.8
    thumbs.append((t, rgb[::4, ::4], fin[::4, ::4])); print(t, summ[t], flush=True)
json.dump(summ, open("out/final/summary.json", "w"), indent=1)
n = len(thumbs); fig, ax = plt.subplots(2, n, figsize=(1.6 * n, 14))
for i, (t, rgb, fin) in enumerate(thumbs):
    ax[0, i].imshow(rgb, aspect="auto"); ax[1, i].imshow(fin, cmap=cm, vmin=0, vmax=7, aspect="auto", interpolation="nearest")
    ax[0, i].set_title(t + (" (HO)" if t in S.HELD else ""), fontsize=9)
    for a in ax[:, i]: a.set_xticks([]); a.set_yticks([])
fig.suptitle("Flight 26-681-00, all 19 tracks. Top: true colour. Bottom: self-learned classes "
             "(red INTERIM fire, orange column smoke, cyan cloud, yellow veil, tan smoke, green land, blue water). HO = held out", fontsize=10)
plt.tight_layout(); plt.savefig("out/final/flight_contact_sheet.png", dpi=70); print("done")
