"""Instrument-refereed self-improvement loop (2026-12-04). Replaces the click-refereed code/autoloop.py.

Why: Hades is not an expert grader ("my input I'm not even sure either"), and clicking every round defeats self-training.
So the loop grades itself against INSTRUMENTS that saw the same scene and that it never trains on:
  * CPL lidar (same ER-2, same flight; code/cpl_referee.py): top layer at nadir, about 3000 columns.
    Split by pass: EVEN tracks steer the loop (accept/reject), ODD tracks are a hidden test the loop never optimises.
    If the odd score falls while the even score rises, the loop is overfitting the referee: it is flagged in the log.
  * GOES-18 NOAA L2 products (code/goes_referee.py): smoke (ADP), cloud mask (ACM), per 3 km pixel. Used as guardrails.
  * Physics: the model must keep reproducing its own physics teacher on held-out tracks.
Hades's clicks are NOT a referee any more. They are reported as "a reviewer's opinion" only, and the loop's first move is
to try training without them (Hades 2026-12-04: drop the clicks once a physics teacher works).

Each iteration: change ONE setting of the champion (model settings or a physics-teacher threshold), retrain, predict
all 19 tracks, score. Accept only if CPL-even balanced agreement improves by > 0.5 points AND every guardrail passes:
  GA GOES smoke found by MASTER  >= champion - 2 points
  GB MASTER clear but GOES smoke <= champion + 0.5 points
  GC MASTER cloud confirmed by GOES >= champion - 5 points
  GD CPL-even 'clear' agreement >= champion - 3 points (stops "call everything smoke/cloud" from winning)
  G3 no class with >= 0.1 % share on a held-out track falls below half of the champion's share
  G4 low-confidence (< 0.6) share <= 5 % on every held-out track
  G5 agreement with its own physics teacher on held-out tracks >= 0.99
Not tuned (Hades's rules): COLUMN_RADIUS_PX, the fire mask, the class definitions.

Safety: never touches flight 26-691-00 (selflearn.load refuses it); never writes out/selflearn or out/final (the shipped
model); never commits or pushes. Champion: out/instloop/champion.json; it becomes the shipped model only after Hades
approves. Stop early: create out/instloop/STOP.
usage: python -I code/instrument_loop.py [max_iterations]
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import contextlib, glob, io, json, os, random, runpy, shutil, sys, time
import numpy as np
import selflearn as S
import cpl_referee as C
import goes_referee as G

OUT = "out/instloop"; os.makedirs(OUT, exist_ok=True)
LOG = f"{OUT}/log.jsonl"; CHAMP = f"{OUT}/champion.json"
FILES = {os.path.basename(f).split("_")[2]: f for f in sorted(glob.glob("l1b/MASTERL1B_2668100_*.hdf"))}
EVEN = [t for t in FILES if int(t) % 2 == 0]; ODD = [t for t in FILES if int(t) % 2 == 1]
OK = {"SMOKE": {3, 6}, "THIN_SMOKE": {3}, "COLUMN_SMOKE": {6, 3}, "CLOUD": {7}, "VEIL": {2}, "LAND": {4},
      "BURN_SCAR": {4}, "WATER": {5}, "FIRE": {1}}
SHARE = [(6, "column_smoke"), (7, "detached_cloud"), (2, "veil"), (3, "smoke"), (4, "land"), (5, "water"), (1, "fire")]
SPACE = {"W_CLICK": [0.0, 100.0],
         "HGB.max_leaf_nodes": [31, 63, 127], "HGB.learning_rate": [0.05, 0.1, 0.2], "HGB.max_iter": [200, 300, 500],
         "HGB.l2_regularization": [0.0, 1.0, 5.0], "PER_CLASS": [10000, 15000, 30000],
         "LAND_PLUME_GAP": [20, 30, 40, 50], "PLUME_REACH_PX": [75, 100, 125], "VEIL_MIN_PX": [10, 25, 50],
         "TEACH.top_bt": [273.0, 278.0, 283.0], "TEACH.top_r19": [0.015, 0.02, 0.025],
         "TEACH.veil_btd": [1.4, 1.6, 1.8, 2.2], "TEACH.veil_r19": [0.012, 0.015, 0.018, 0.022],
         "TEACH.veil_bt_hi": [288.0, 290.0, 292.0, 295.0], "TEACH.thin_ex": [0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.055],
         "TEACH.veil2_on": [0, 1], "TEACH.veil2_dep": [-1.0, -0.17, 0.5], "TEACH.veil2_r188": [0.016, 0.018, 0.022],
         "TEACH.fuse_on": [0, 1, 2], "TEACH.fuse_p": [0.5, 0.6, 0.7], "TEACH.fuse_r188": [0.010, 0.012, 0.015]}
BASE = {"W_CLICK": 100.0, "HGB.max_leaf_nodes": 63, "HGB.learning_rate": 0.1, "HGB.max_iter": 300,
        "HGB.l2_regularization": 1.0, "PER_CLASS": 15000, "LAND_PLUME_GAP": 30, "PLUME_REACH_PX": 100, "VEIL_MIN_PX": 25,
        "TEACH.top_bt": 278.0, "TEACH.top_r19": 0.02, "TEACH.veil_btd": 1.8, "TEACH.veil_r19": 0.018,
        "TEACH.veil_bt_hi": 290.0, "TEACH.thin_ex": 0.045, "TEACH.veil2_on": 0, "TEACH.veil2_dep": -0.17, "TEACH.veil2_r188": 0.018,
        "TEACH.fuse_on": 0, "TEACH.fuse_p": 0.6, "TEACH.fuse_r188": 0.012}
# queued tries; each is a dict of settings changed together
FIRST = [{"W_CLICK": 0.0},                                         # Hades: try dropping the clicks first
         # thin cloud over smoke rule (code/cloud_study.py). Plain rule (r188 > 0.018, dep < -0.17): CPL +10 pt on both
         # even and odd, but GOES smoke found fell 98.5 -> 93.6 (GA). Stricter versions keep more smoke:
         {"TEACH.veil2_on": 1, "TEACH.veil2_r188": 0.022},
         {"TEACH.veil2_on": 1, "TEACH.veil2_dep": -1.0},
         {"TEACH.veil2_on": 1, "TEACH.veil2_r188": 0.022, "TEACH.veil2_dep": -1.0},
         # SIT-FUSE fusion (code/sitfuse_names.py; cluster meanings learned on even passes only)
         {"TEACH.fuse_on": 1}, {"TEACH.fuse_on": 2}, {"TEACH.fuse_on": 2, "TEACH.fuse_p": 0.5}]

def say(msg): print(f"INSTLOOP {time.strftime('%H:%M:%S')} {msg}", flush=True)

def apply(cfg):
    S.HGB = dict(S.HGB); S.TEACH = dict(S.TEACH)
    for k, v in cfg.items():
        if k.startswith("HGB."): S.HGB[k[4:]] = v
        elif k.startswith("TEACH."): S.TEACH[k[6:]] = v
        else: setattr(S, k, v)

def run(cfg, tag):
    d = f"{OUT}/{tag}"; os.makedirs(d, exist_ok=True); apply(cfg); S.RNG = np.random.default_rng(0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        model = S.main(out=d, heldout=False)                       # trains on the 15 non-held-out tracks
    open(f"{d}/train.log", "w", encoding="utf-8").write(buf.getvalue())
    finals, lowconf, tagree = {}, {}, {}
    for t, f in FILES.items():                                     # same pipeline as code/predict_all.py
        b, mu, *_ = S.load(f); F = S.features(b, mu); lab, hot = S.autolabel(b)
        prob = S.predict(model, F, b); pred = S.despeckle(model.classes_[prob.argmax(-1)].astype(np.uint8), prob, model.classes_)
        pred = S.plume_guard(pred, prob, model.classes_, lab, b); fin = S.apply_rule(pred, hot); fin[S.fire_mask(b)] = 1
        finals[t] = fin
        if t in S.HELD:
            m = lab > 0; tagree[t] = round(float((pred[m] == lab[m]).mean()), 4)
            lowconf[t] = round(100 * float((prob.max(-1) < 0.6).mean()), 2)
        del F, prob
    trk = C.tracks()
    ce, _ = C.score(lambda t: finals[t], trk={t: v for t, v in trk.items() if t in EVEN}, c=CURTAIN)
    co, _ = C.score(lambda t: finals[t], trk={t: v for t, v in trk.items() if t in ODD}, c=CURTAIN)
    gres = {t: G.score_track(t, info, fin_classes=finals[t])[0] for t, info in GOES.items()}
    gs = G.summarize(gres)
    hits = [bool(finals[c["track"]][c["line"], c["px"]] in OK[c["cls"]]) for c in CLICKS if c["cls"] in OK]
    m = {"cpl_even": ce["balanced_agree_%"], "cpl_even_per": {k: v["agree_%"] for k, v in ce["per_cpl_class"].items()},
         "cpl_odd": co["balanced_agree_%"], "cpl_odd_per": {k: v["agree_%"] for k, v in co["per_cpl_class"].items()},
         "goes": {k: v for k, v in gs.items() if k != "totals"},
         "clicks_opinion": f"{sum(hits)}/{len(hits)}" + (" (trained on them)" if cfg["W_CLICK"] > 0 else " (not trained on)"),
         "share": {t: {n: round(100 * float((finals[t] == k).mean()), 2) for k, n in SHARE} for t in S.HELD},
         "lowconf": lowconf, "teacher_agree": tagree}
    np.savez_compressed(f"{d}/finals.npz", **{f"t{t}": v for t, v in finals.items()})
    json.dump(m, open(f"{d}/metrics.json", "w", encoding="utf-8"), indent=1)
    return m

def guard(m, c):
    bad, g, cg = [], m["goes"], c["goes"]
    if g["goes_smoke_found_by_master_%"] < cg["goes_smoke_found_by_master_%"] - 2: bad.append("GA goes smoke found")
    if g["master_clear_but_goes_smoke_%"] > cg["master_clear_but_goes_smoke_%"] + 0.5: bad.append("GB clear but goes smoke")
    if (g["master_cloud_confirmed_by_goes_%"] or 0) < (cg["master_cloud_confirmed_by_goes_%"] or 0) - 5: bad.append("GC cloud confirmed")
    if m["cpl_even_per"].get("clear", 0) < c["cpl_even_per"].get("clear", 0) - 3: bad.append("GD cpl clear")
    for t in S.HELD:
        for k, n in SHARE:
            if c["share"][t][n] >= 0.1 and m["share"][t][n] < 0.5 * c["share"][t][n]: bad.append(f"G3 t{t} {n}")
        if m["lowconf"][t] > 5: bad.append(f"G4 t{t}")
        if m["teacher_agree"][t] < 0.99: bad.append(f"G5 t{t}")
    return bad

def figure(tag, prev_tag):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from PIL import Image
    show = ["01", "05", "09", "13", "18"]
    with np.load(f"{OUT}/{prev_tag}/finals.npz") as a, np.load(f"{OUT}/{tag}/finals.npz") as b2:
        old = {t: a[f"t{t}"] for t in show}; new = {t: b2[f"t{t}"] for t in show}
    fig, ax = plt.subplots(1, 5, figsize=(30, 13))
    for x, t in zip(ax, show):
        o, n = old[t], new[t]; x.imshow(np.asarray(Image.open(f"out/clicktool/img/t{t}_true.jpg")), aspect="auto")
        ov = np.zeros(o.shape + (4,)); ch = o != n
        ov[ch & np.isin(n, [3, 6])] = [1, 0, 1, .6]; ov[ch & np.isin(o, [3, 6]) & ~np.isin(n, [3, 6])] = [0, 1, 0, .7]
        ov[ch & np.isin(n, [2, 7])] = [0, .6, 1, .7]
        x.imshow(ov, aspect="auto", interpolation="nearest"); x.set_xticks([])
        x.set_title(f"track {t}{' (held out)' if t in S.HELD else ''}: {100 * ch.mean():.2f}% changed", fontsize=14)
    fig.suptitle(f"instrument loop {tag} vs {prev_tag}. magenta became smoke, green stopped being smoke, blue became cloud/veil", fontsize=15)
    plt.tight_layout(); p = f"{OUT}/{tag}_vs_{prev_tag}.png"; plt.savefig(p, dpi=50); plt.close(fig)
    runpy.run_path("code/archive_pictures.py", run_name="keep")
    return p

if __name__ == "__main__":
    max_it = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    CURTAIN = dict(np.load(f"{C.OUT}/curtain.npz"))
    GOES = json.load(open("data/goes18/fetched.json", encoding="utf-8"))
    CLICKS = json.load(open(S.CLICK_FILE, encoding="utf-8"))["clicks"]
    say(f"start: referees CPL (even {EVEN} steer, odd {ODD} hidden test), GOES-18 on {len(GOES)} tracks; max {max_it} iterations")
    state = json.load(open(CHAMP, encoding="utf-8")) if os.path.exists(CHAMP) else None
    if state is None:
        say("scoring baseline = shipped settings")
        m = run(dict(BASE), "iter00")
        state = {"cfg": dict(BASE), "tag": "iter00", **m, "base_odd": m["cpl_odd"], "tried": [json.dumps(BASE, sort_keys=True)], "it": 0}
        json.dump(state, open(CHAMP, "w", encoding="utf-8"), indent=1)
        open(LOG, "a", encoding="utf-8").write(json.dumps({"it": 0, "tag": "iter00", "decision": "BASELINE", "cfg": BASE, **{k: m[k] for k in
                                               ("cpl_even", "cpl_odd", "cpl_even_per", "goes", "clicks_opinion")}}) + "\n")
        say(f"baseline CPL even {m['cpl_even']}% odd {m['cpl_odd']}% | GOES {m['goes']} | clicks {m['clicks_opinion']}")
    state["tried"] = [json.dumps(dict(BASE, **json.loads(x)), sort_keys=True) for x in state["tried"]]   # old entries: fill new keys with defaults
    for k0, v0 in BASE.items(): state["cfg"].setdefault(k0, v0)      # settings added after the champion was saved
    rng = random.Random(len(state["tried"]))
    queue = [ch for ch in FIRST if any(state["cfg"].get(a) != v for a, v in ch.items())
             and json.dumps(dict(state["cfg"], **ch), sort_keys=True) not in state["tried"]]
    for _ in range(max_it):
        if os.path.exists(f"{OUT}/STOP"): say("STOP file found, stopping"); break
        if queue:
            ch = queue.pop(0); cand = dict(state["cfg"], **ch)
        else:
            for _ in range(500):
                k = rng.choice(list(SPACE)); v = rng.choice([x for x in SPACE[k] if x != state["cfg"][k]])
                ch = {k: v}; cand = dict(state["cfg"], **ch)
                if json.dumps(cand, sort_keys=True) not in state["tried"]: break
            else:
                say("search space exhausted around the champion, stopping"); break
        state["it"] += 1; tag = f"iter{state['it']:02d}"; t0 = time.time()
        say(f"{tag} try " + ", ".join(f"{a}: {state['cfg'][a]} -> {v}" for a, v in ch.items()))
        try:
            m = run(cand, tag)
        except Exception as e:
            say(f"{tag} ERROR {type(e).__name__}: {e}"); state["tried"].append(json.dumps(cand, sort_keys=True))
            json.dump(state, open(CHAMP, "w", encoding="utf-8"), indent=1); continue
        bad = guard(m, state); win = m["cpl_even"] > state["cpl_even"] + 0.5
        dec = "ACCEPT" if (win and not bad) else "REJECT"
        why = ("better on CPL-even and guardrails pass" if dec == "ACCEPT" else "guardrails: " + ", ".join(bad[:5]) if bad
               else f"not better by > 0.5 pt on CPL-even ({m['cpl_even']} vs {state['cpl_even']})")
        warn = "OVERFIT? odd test fell >2 pt below baseline" if dec == "ACCEPT" and m["cpl_odd"] < state["base_odd"] - 2 else None
        fig = figure(tag, state["tag"]) if dec == "ACCEPT" else None
        open(LOG, "a", encoding="utf-8").write(json.dumps({"it": state["it"], "tag": tag, "change": {a: [state["cfg"][a], v] for a, v in ch.items()}, "cfg": cand,
            "cpl_even": m["cpl_even"], "cpl_odd": m["cpl_odd"], "champion_even": state["cpl_even"], "champion_odd": state["cpl_odd"],
            "cpl_even_per": m["cpl_even_per"], "goes": m["goes"], "clicks_opinion": m["clicks_opinion"], "guard_fail": bad,
            "decision": dec, "why": why, "warning": warn, "figure": fig, "minutes": round((time.time() - t0) / 60, 1)}) + "\n")
        say(f"{tag} {dec}: CPL even {m['cpl_even']} (champ {state['cpl_even']}), odd test {m['cpl_odd']} (champ {state['cpl_odd']}), "
            f"clicks {m['clicks_opinion']} - {why}{' - ' + warn if warn else ''} [{(time.time() - t0) / 60:.1f} min]")
        state["tried"].append(json.dumps(cand, sort_keys=True))
        if dec == "ACCEPT":
            old = state["tag"]; state.update({"cfg": cand, "tag": tag, **m})
            if old != "iter00": shutil.rmtree(f"{OUT}/{old}", ignore_errors=True)    # keep baseline + current champion maps
        elif not bad:
            shutil.rmtree(f"{OUT}/{tag}", ignore_errors=True)                         # keep guard-failed runs for review
        json.dump(state, open(CHAMP, "w", encoding="utf-8"), indent=1)
    say(f"DONE: champion {state['tag']} CPL even {state['cpl_even']} odd {state['cpl_odd']} cfg changes "
        f"{ {k: v for k, v in state['cfg'].items() if BASE.get(k) != v} }")
