"""ONE-TIME test run on flight 26-691-00 (8 Sep 2026, Montana/Idaho, 9 tracks). Hades's go: 2026-12-04 ("Yes, run it").

The shipped model is applied FROZEN: no training, no tuning, no knob change, nothing learned from this flight.
Every step is the same as code/predict_all.py. L1B: public ASAP share, MASTERL1BV01_20260908.tgz -> l1b_691/.
Outputs: out/f691/tNN_classes.npz, out/f691/summary.json, out/f691/flight_contact_sheet.png. Nothing in out/final changes.
usage: HADES_GO_691=2026-12-04 python code/run_f691.py
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import glob, json, os, pickle, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import selflearn as S

OUT = "out/f691"; os.makedirs(OUT, exist_ok=True)
model = pickle.load(open("out/selflearn/model.pkl", "rb"))
files = sorted(glob.glob("l1b_691/MASTERL1B_2669100_*.hdf"))
assert files, "no 26-691-00 granules in l1b_691/"
cm = ListedColormap(["#000", "#ff2222", "#ffee55", "#d9b26f", "#2e9e3c", "#1e5aff", "#ff9900", "#33ddff"])
summ, thumbs = {}, []
for f in files:
    t = os.path.basename(f).split("_")[2]
    b, mu, lat, lon = S.load(f); F = S.features(b, mu); lab, hot = S.autolabel(b)
    prob = S.predict(model, F, b); pred = S.despeckle(model.classes_[prob.argmax(-1)].astype(np.uint8), prob, model.classes_)
    pred = S.plume_guard(pred, prob, model.classes_, lab, b)
    fin = S.apply_rule(pred, hot); conf = prob.max(-1)
    fin[S.fire_mask(b)] = 1
    np.savez_compressed(f"{OUT}/t{t}_classes.npz", classes=fin, conf=conf.astype(np.float16), lat=lat, lon=lon)
    summ[t] = {"share_%": {n: round(100 * float((fin == k).mean()), 2) for k, n in
                           [(1, "fire_interim"), (6, "column_smoke"), (7, "detached_cloud"), (2, "veil"), (3, "smoke"), (4, "land"), (5, "water")]},
               "low_conf_%": round(100 * float((conf < 0.6).mean()), 2),
               "teacher_agree_%": round(100 * float((pred[lab > 0] == lab[lab > 0]).mean()), 2) if (lab > 0).any() else None}
    rgb = np.dstack([np.clip(b[i] / np.percentile(b[i], 98), 0, 1) for i in (4, 2, 0)]) ** 0.8
    thumbs.append((t, rgb[::4, ::4], fin[::4, ::4])); print(t, summ[t], flush=True)
    del b, F, prob
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
n = len(thumbs); fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 14))
for i, (t, rgb, fin) in enumerate(thumbs):
    ax[0, i].imshow(rgb, aspect="auto"); ax[1, i].imshow(fin, cmap=cm, vmin=0, vmax=7, aspect="auto", interpolation="nearest")
    ax[0, i].set_title(t, fontsize=10)
    for a in ax[:, i]: a.set_xticks([]); a.set_yticks([])
fig.suptitle("26-691-00 (8 Sep 2026), shipped model applied frozen. red fire, yellow veil/thin cloud, tan smoke, green land, "
             "blue water, orange column smoke, cyan detached cloud", fontsize=11)
plt.tight_layout(); plt.savefig(f"{OUT}/flight_contact_sheet.png", dpi=70)
