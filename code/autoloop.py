"""SUPERSEDED 2026-12-04 by code/instrument_loop.py (kept for the record; do not run).

Autonomous improvement loop (Hades, 2026-12-04: "train by itself and improve, and you watch it").

Each iteration proposes one change to the champion configuration, retrains, scores against a FIXED referee,
checks guardrails, and keeps the change only if it wins. Self-training on its own guesses is NOT used (it drifted).

Referee (test clicks, never trained on):
  * track 01 clicks at line >= 950 (the line split): the loop trains with only the line < 950 clicks;
  * every click on held-out tracks 05/09/13/18. Held-out tracks are never trained on, so their clicks are pure test
    data. They join the referee automatically as soon as an export containing them lands in labels/ or Downloads/.
Guardrails, all against the current champion:
  G1 track 09 column/detached-cloud shares within ±0.5 points (Hades accepted those outlines);
  G2 land and smoke shares within ±3 points on every held-out track (no wholesale drift);
  G3 no class that had >= 0.1 % in the champion falls below half of it;
  G4 low-confidence (< 0.6) share <= 5 % on every held-out track;
  G5 agreement with the physics teacher on held-out tracks >= 0.995.
Accept = strictly more test clicks correct AND all guardrails pass. A tie keeps the champion.
Hades-fixed rules are NOT tuned: COLUMN_RADIUS_PX, the fire mask, the class definitions.

Safety: never touches flight 26-691-00 (selflearn.load refuses it); never overwrites out/selflearn or out/final
(the shipped model); never commits or pushes. The champion lives in out/autoloop/champion.json and becomes the
shipped model only after Hades approves. Stop early: create out/autoloop/STOP.
usage: python -I code/autoloop.py [max_iterations]
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import contextlib, copy, glob, io, json, os, pickle, random, runpy, shutil, sys, time
import numpy as np
import selflearn as S

OUT = "out/autoloop"; os.makedirs(OUT, exist_ok=True)
LOG = f"{OUT}/log.jsonl"; CHAMP = f"{OUT}/champion.json"
CORR = {f"t01-00{i}": "COLUMN_SMOKE" for i in range(56, 68)}   # Hades 2026-12-04: wrong key, these are column smoke
OK = {"SMOKE": {3, 6}, "THIN_SMOKE": {3}, "COLUMN_SMOKE": {6, 3}, "CLOUD": {7}, "VEIL": {2}, "LAND": {4},
      "BURN_SCAR": {4}, "WATER": {5}, "FIRE": {1}}
SPACE = {"HGB.max_leaf_nodes": [31, 63, 127], "HGB.learning_rate": [0.05, 0.1, 0.2], "HGB.max_iter": [200, 300, 500],
         "HGB.l2_regularization": [0.0, 1.0, 5.0], "W_CLICK": [30.0, 100.0, 300.0], "LAND_PLUME_GAP": [20, 30, 40, 50],
         "PLUME_REACH_PX": [75, 100, 125], "PER_CLASS": [10000, 15000, 30000], "VEIL_MIN_PX": [10, 25, 50]}
BASE = {"HGB.max_leaf_nodes": 63, "HGB.learning_rate": 0.1, "HGB.max_iter": 300, "HGB.l2_regularization": 1.0,
        "W_CLICK": 100.0, "LAND_PLUME_GAP": 30, "PLUME_REACH_PX": 100, "PER_CLASS": 15000, "VEIL_MIN_PX": 25}
SHARE = [(6, "column_smoke"), (7, "detached_cloud"), (2, "veil"), (3, "smoke"), (4, "land"), (5, "water"), (1, "fire")]

def say(msg): print(f"AUTOLOOP {time.strftime('%H:%M:%S')} {msg}", flush=True)

def refresh_clicks():
    """Newest Hades export (labels/ or Downloads/) + known corrections -> labels/clicks_current.json."""
    cands = glob.glob("labels/hades_swath_clicks_*.json") + glob.glob(os.path.expanduser("~/Downloads/hades_swath_clicks_*.json"))
    best, n = None, -1
    for f in cands:
        try:
            k = len(json.load(open(f, encoding="utf-8"))["clicks"])
        except Exception:
            continue
        if k > n: best, n = f, k
    d = json.load(open(best, encoding="utf-8"))
    if os.path.dirname(os.path.abspath(best)) != os.path.abspath("labels"):   # keep every export locally (not in git)
        dst = "labels/" + os.path.basename(best)
        if os.path.exists(dst) and open(dst, "rb").read() != open(best, "rb").read():
            dst = dst[:-5] + time.strftime("_%H%M%S") + ".json"          # never overwrite a different labels file
        if not os.path.exists(dst): shutil.copy2(best, dst)
    for c in d["clicks"]:
        if c["id"] in CORR and c["cls"] != CORR[c["id"]]: c["cls"] = CORR[c["id"]]
    d["source_file"] = os.path.basename(best)
    json.dump(d, open("labels/clicks_current.json", "w", encoding="utf-8"), indent=1)
    return d

def is_test(c): return c["track"] in S.HELD or (c["track"] == "01" and c["line"] >= 950)

def apply(cfg):
    S.HGB = dict(S.HGB)
    for k, v in cfg.items():
        if k.startswith("HGB."): S.HGB[k[4:]] = v
        else: setattr(S, k, v)

def run(cfg, tag, clicks):
    """Train with cfg (training clicks only), return metrics."""
    d = f"{OUT}/{tag}"; apply(cfg); S.RNG = np.random.default_rng(0); S.CLICK_FILE = "labels/clicks_current.json"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        model = S.main(click_keep=lambda c: not is_test(c), out=d, click_path=S.CLICK_FILE)
    open(f"{d}/train.log", "w", encoding="utf-8").write(buf.getvalue())
    res = json.load(open(f"{d}/results.json"))
    maps = {t: np.load(f"{d}/t{t}_pred.npz") for t in S.HELD}
    # track 01 map for the line-split clicks (same pipeline as predict_all, minus file output)
    model = pickle.load(open(f"{d}/model.pkl", "rb"))
    b, F, lab, hot, fire = T01
    prob = S.predict(model, F, b); pred = S.despeckle(model.classes_[prob.argmax(-1)].astype(np.uint8), prob, model.classes_)
    pred = S.plume_guard(pred, prob, model.classes_, lab, b); fin01 = S.apply_rule(pred, hot); fin01[fire] = 1
    finals = {t: maps[t]["final"].copy() for t in S.HELD}
    for t in S.HELD: finals[t][FIRE[t]] = 1
    finals["01"] = fin01
    test = [c for c in clicks if is_test(c) and c["cls"] in OK]
    hits = [bool(finals[c["track"]][c["line"], c["px"]] in OK[c["cls"]]) for c in test]
    per = {}
    for c, h in zip(test, hits): per.setdefault(c["cls"], [0, 0]); per[c["cls"]][0] += h; per[c["cls"]][1] += 1
    m = {"score": int(sum(hits)), "n_test": len(test), "per_class": per,
         "share": {t: {n: round(100 * float((finals[t] == k).mean()), 2) for k, n in SHARE} for t in S.HELD},
         "lowconf": {t: round(100 * float((maps[t]["conf"].astype(float) < 0.6).mean()), 2) for t in S.HELD},
         "teacher_agree": {t: res["heldout"][t]["agree_with_autolabels_on_heldout"] for t in S.HELD}}
    np.savez_compressed(f"{d}/finals.npz", **{f"t{t}": v for t, v in finals.items()})
    for t in S.HELD: os.remove(f"{d}/t{t}_pred.npz")                    # finals.npz keeps what matters (disk)
    return m

def guard(m, c):
    bad = []
    for n in ("column_smoke", "detached_cloud"):
        if abs(m["share"]["09"][n] - c["share"]["09"][n]) > 0.5: bad.append(f"G1 t09 {n}")
    for t in S.HELD:
        for n in ("land", "smoke"):
            if abs(m["share"][t][n] - c["share"][t][n]) > 3: bad.append(f"G2 t{t} {n}")
        for k, n in SHARE:
            if c["share"][t][n] >= 0.1 and m["share"][t][n] < 0.5 * c["share"][t][n]: bad.append(f"G3 t{t} {n}")
        if m["lowconf"][t] > 5: bad.append(f"G4 t{t}")
        if m["teacher_agree"][t] < 0.995: bad.append(f"G5 t{t}")
    return bad

def figure(tag, prev_tag):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from PIL import Image
    a, b2 = np.load(f"{OUT}/{prev_tag}/finals.npz"), np.load(f"{OUT}/{tag}/finals.npz")
    fig, ax = plt.subplots(1, 5, figsize=(30, 13))
    for x, t in zip(ax, ["01"] + S.HELD):
        o, n = a[f"t{t}"], b2[f"t{t}"]; im = np.asarray(Image.open(f"out/clicktool/img/t{t}_true.jpg")); x.imshow(im, aspect="auto")
        ov = np.zeros(o.shape + (4,)); ch = o != n; ov[ch & (n == 3)] = [1, 0, 1, .6]; ov[ch & (o == 3)] = [0, 1, 0, .7]
        ov[ch & (n != 3) & (o != 3)] = [1, .6, 0, .7]; x.imshow(ov, aspect="auto", interpolation="nearest")
        x.set_title(f"track {t}{'' if t == '01' else ' (held out)'}: {100 * ch.mean():.2f}% changed", fontsize=14); x.set_xticks([])
    fig.suptitle(f"autoloop {tag} vs {prev_tag}. magenta = became smoke, green = stopped being smoke, orange = other change", fontsize=15)
    plt.tight_layout(); p = f"{OUT}/{tag}_vs_{prev_tag}.png"; plt.savefig(p, dpi=50); plt.close(fig)
    runpy.run_path("code/archive_pictures.py", run_name="keep")
    return p

if __name__ == "__main__":
    max_it = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    clicks = refresh_clicks()["clicks"]
    say(f"start: {len(clicks)} clicks, {sum(is_test(c) for c in clicks)} test clicks "
        f"({sum(c['track'] in S.HELD for c in clicks)} on held-out tracks), max {max_it} iterations")
    b, mu, *_ = S.load(glob.glob("l1b/*_01_*.hdf")[0]); lab, hot = S.autolabel(b)
    T01 = (b, S.features(b, mu), lab, hot, S.fire_mask(b))
    FIRE = {t: S.fire_mask(S.load(glob.glob(f"l1b/*_{t}_*.hdf")[0])[0]) for t in S.HELD}
    state = json.load(open(CHAMP)) if os.path.exists(CHAMP) else None
    if state is None or state.get("n_test") != sum(is_test(c) for c in clicks):
        cfg = state["cfg"] if state else dict(BASE)
        say("scoring champion " + ("(new test clicks found)" if state else "(baseline = shipped settings)"))
        m = run(cfg, "champion_eval" if state else "iter00", clicks)
        state = {"cfg": cfg, "tag": "champion_eval" if state else "iter00", **m,
                 "tried": state["tried"] if state else [json.dumps(cfg, sort_keys=True)], "it": state["it"] if state else 0}
        json.dump(state, open(CHAMP, "w"), indent=1)
        open(LOG, "a").write(json.dumps({"it": state["it"], "tag": state["tag"], "cfg": cfg, "score": m["score"],
                                         "n_test": m["n_test"], "decision": "BASELINE", "per_class": m["per_class"]}) + "\n")
        say(f"champion score {m['score']}/{m['n_test']} {m['per_class']}")
    rng = random.Random(len(state["tried"]))
    for _ in range(max_it):
        if os.path.exists(f"{OUT}/STOP"): say("STOP file found, stopping"); break
        new = refresh_clicks()["clicks"]
        if sum(is_test(c) for c in new) != state["n_test"]:
            say("new test clicks arrived: restart the loop to rescore the champion first"); break
        for _ in range(200):
            k = rng.choice(list(SPACE)); v = rng.choice([x for x in SPACE[k] if x != state["cfg"][k]])
            cand = dict(state["cfg"], **{k: v})
            if json.dumps(cand, sort_keys=True) not in state["tried"]: break
        else:
            say("search space exhausted around the champion, stopping"); break
        state["it"] += 1; tag = f"iter{state['it']:02d}"; t0 = time.time()
        say(f"{tag} try {k}: {state['cfg'][k]} -> {v}")
        try:
            m = run(cand, tag, clicks)
        except Exception as e:
            say(f"{tag} ERROR {type(e).__name__}: {e}"); state["tried"].append(json.dumps(cand, sort_keys=True)); continue
        bad = guard(m, state); win = m["score"] > state["score"]
        dec = "ACCEPT" if (win and not bad) else "REJECT"
        why = "better and guardrails pass" if dec == "ACCEPT" else ("guardrails: " + ", ".join(bad[:4]) if bad else "not better (tie keeps champion)" if m["score"] == state["score"] else "worse")
        fig = figure(tag, state["tag"]) if dec == "ACCEPT" else None
        open(LOG, "a").write(json.dumps({"it": state["it"], "tag": tag, "change": {k: [state["cfg"][k], v]}, "cfg": cand,
                                         "score": m["score"], "n_test": m["n_test"], "champion_score": state["score"],
                                         "per_class": m["per_class"], "guard_fail": bad, "decision": dec, "why": why,
                                         "figure": fig, "minutes": round((time.time() - t0) / 60, 1)}) + "\n")
        say(f"{tag} {dec}: score {m['score']}/{m['n_test']} vs champion {state['score']}/{state['n_test']} ({why}) "
            f"[{(time.time() - t0) / 60:.1f} min]")
        state["tried"].append(json.dumps(cand, sort_keys=True))
        if dec == "ACCEPT":
            state.update({"cfg": cand, "tag": tag, **m})
        else:
            shutil.rmtree(f"{OUT}/{tag}", ignore_errors=True) if not bad else None   # keep guard-failed runs for review
        json.dump(state, open(CHAMP, "w"), indent=1)
    say(f"DONE: champion {state['tag']} score {state['score']}/{state['n_test']} cfg {json.dumps(state['cfg'])}")
