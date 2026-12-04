"""Is the model stable? (asked by Hades 2026-12-04 before any large-scale / GPU training)

1. Seed stability: retrain with 3 different training samples (RNG seeds 1-3). Compare the held-out maps of tracks
   05/09/13/18 with the shipped model (seed 0): per-class IoU and pixel agreement.
2. Rule sensitivity: on the shipped model's held-out predictions, move each hand-set rule by about ±25 % and count the
   pixels that change class (COLUMN_RADIUS_PX, PLUME_REACH_PX).
   LAND_PLUME_GAP needs a retrain, so it is tested at 20 and 40 px with seed 0.
Writes out/stability/stability.json. Takes about 30 min on CPU.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import glob, json, os, sys
import numpy as np
import selflearn as S

OUT = "out/stability"; os.makedirs(OUT, exist_ok=True)
NAMES = {6: "column_smoke", 7: "detached_cloud", 2: "veil", 3: "smoke", 4: "land"}

def finals(d):
    return {t: np.load(f"{d}/t{t}_pred.npz")["final"] for t in S.HELD}

def compare(a, b):
    r = {}
    for t in S.HELD:
        x, y = a[t], b[t]; r[t] = {"agree_%": round(100 * float((x == y).mean()), 2)}
        for k, n in NAMES.items():
            u = ((x == k) | (y == k)).sum()
            r[t][f"iou_{n}"] = round(float(((x == k) & (y == k)).sum() / u), 3) if u else None
    return r

base = finals("out/selflearn")
res = {"seed": {}, "land_gap": {}, "rules": {}}
runs = [("seed", s, dict(seed=s)) for s in (1, 2, 3)] + [("land_gap", g, dict(gap=g)) for g in (20, 40)]
for kind, val, cfg in runs:
    d = f"{OUT}/{kind}{val}"
    if not os.path.exists(f"{d}/t18_pred.npz"):
        S.RNG = np.random.default_rng(cfg.get("seed", 0)); S.LAND_PLUME_GAP = cfg.get("gap", 30)
        S.main(out=d)
        S.LAND_PLUME_GAP = 30
    res[kind][str(val)] = compare(base, finals(d)); print(kind, val, {t: v["agree_%"] for t, v in res[kind][str(val)].items()}, flush=True)

# rule sensitivity on the shipped held-out predictions (no retrain)
for t in S.HELD:
    d = np.load(f"out/selflearn/t{t}_pred.npz"); pred, hot, fin = d["pred"], d["hot"], d["final"]
    for R in (150, 250):
        res["rules"].setdefault(f"column_radius_{R}", {})[t] = round(100 * float((S.apply_rule(pred, hot, R) != fin).mean()), 3)
print("rules", res["rules"], flush=True)
# plume guard reach needs prob; recompute for one held-out track
import pickle
model = pickle.load(open("out/selflearn/model.pkl", "rb"))
for t in S.HELD:
    b, mu, *_ = S.load(glob.glob(f"l1b/*_{t}_*.hdf")[0]); F = S.features(b, mu); lab, hot = S.autolabel(b)
    prob = S.predict(model, F, b); p0 = S.despeckle(model.classes_[prob.argmax(-1)].astype(np.uint8), prob, model.classes_)
    ref = S.plume_guard(p0, prob, model.classes_, lab, b)
    for R in (75, 125):
        res["rules"].setdefault(f"plume_reach_{R}", {})[t] = round(100 * float((S.plume_guard(p0, prob, model.classes_, lab, b, R) != ref).mean()), 3)
    print(t, "plume reach done", flush=True)
json.dump(res, open(f"{OUT}/stability.json", "w"), indent=1); print(json.dumps(res["rules"], indent=1))
