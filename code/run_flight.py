"""Apply the shipped model, FROZEN, to another MASTER flight (no training, no tuning; same steps as predict_all.py),
plus the guards added 2026-12-04:
  * class 0 = NOT CLASSIFIED where the sun is lower than in training (selflearn.out_of_domain, solar zenith > 75 deg);
  * per-track flag 'scene_unlike_training' when the model agrees with its own physics teacher < 95 % of labelled pixels.
usage: python code/run_flight.py L1B_GLOB OUT_DIR "title"
  e.g. python code/run_flight.py "l1b_0828/MASTERL1B_*.hdf" out/f0828 "26-689-00, 28 Aug 2026"
Flight 26-691-00 still needs HADES_GO_691 (selflearn.load). Outputs: OUT_DIR/tNN_classes.npz, summary.json, contact sheet.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import glob, json, os, pickle, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import selflearn as S

PAT, OUT, TITLE = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""
os.makedirs(OUT, exist_ok=True)
MODEL = os.environ.get("MODEL", "out/selflearn/model.pkl")       # e.g. out/v2/fire_column_water/model.pkl
for k in os.environ.get("V2", "").split(","):                       # e.g. V2=fire_ctx,column_from_fire,open_water
    if k: S.V2[k] = 1
print("model", MODEL, "V2", S.V2, flush=True)
model = pickle.load(open(MODEL, "rb"))
files = sorted(glob.glob(PAT)); assert files, PAT
cm = ListedColormap(["#000", "#ff2222", "#ffee55", "#d9b26f", "#2e9e3c", "#1e5aff", "#ff9900", "#33ddff"])
summ, thumbs = {}, []
for f in files:
    t = os.path.basename(f).split("_")[2]
    b, mu, lat, lon = S.load(f); F = S.features(b, mu); lab, hot = S.autolabel(b)
    prob = S.predict(model, F, b); pred = S.despeckle(model.classes_[prob.argmax(-1)].astype(np.uint8), prob, model.classes_)
    pred = S.plume_guard(pred, prob, model.classes_, lab, b)
    fin = S.apply_rule(pred, hot); conf = prob.max(-1)
    fin[S.fire_mask(b)] = 1
    ood = S.out_of_domain(mu); fin[ood] = 0
    m = (lab > 0) & ~ood; ta = float((pred[m] == lab[m]).mean()) if m.any() else None
    np.savez_compressed(f"{OUT}/t{t}_classes.npz", classes=fin, conf=conf.astype(np.float16), lat=lat, lon=lon)
    summ[t] = {"share_%": {n: round(100 * float((fin == k).mean()), 2) for k, n in
                           [(0, "not_classified_low_sun"), (1, "fire_interim"), (6, "column_smoke"), (7, "detached_cloud"), (2, "veil"), (3, "smoke"), (4, "land"), (5, "water")]},
               "low_conf_%": round(100 * float((conf[~ood] < 0.6).mean()), 2) if (~ood).any() else None,
               "teacher_agree_%": round(100 * ta, 2) if ta is not None else None,
               "scene_unlike_training": bool(ta is not None and ta < S.TEACHER_OK)}
    rgb = np.dstack([np.clip(b[i] / np.percentile(b[i], 98), 0, 1) for i in (4, 2, 0)]) ** 0.8
    thumbs.append((t, rgb[::4, ::4], fin[::4, ::4])); print(t, summ[t], flush=True)
    del b, F, prob
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)
n = len(thumbs); fig, ax = plt.subplots(2, n, figsize=(max(2.2 * n, 8), 14), squeeze=False)
for i, (t, rgb, fin) in enumerate(thumbs):
    ax[0, i].imshow(rgb, aspect="auto"); ax[1, i].imshow(fin, cmap=cm, vmin=0, vmax=7, aspect="auto", interpolation="nearest")
    ax[0, i].set_title(t + (" (unlike training)" if summ[t]["scene_unlike_training"] else ""), fontsize=9)
    for a in ax[:, i]: a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"{TITLE}: shipped model, frozen. black not classified (sun too low), red fire, yellow thin cloud, tan smoke, "
             "green land, blue water, orange column smoke, cyan detached cloud", fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUT}/flight_contact_sheet.png", dpi=70)
