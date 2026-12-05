"""Model v2 candidates (2026-12-04, Hades: "start steps 1 and 2"), graded exactly like the instrument loop on Sand Creek:
CPL even (steer) / odd (hidden), GOES guardrails GA-GD, G3-G5 (instrument_loop.guard) against the shipped champion (iter06).
Candidates switch on selflearn.V2 changes and/or extra training flights (teacher labels only, no clicks):
  fire     fire mask v2 (3.9 um must stand out from surroundings)          VIIRS 375 m: precision 72 -> 95 % on 28 Aug
  column   column rule 'fire-connected' = near a fire-mask pixel
  water    open-water branch in the teacher
  multi    extra training flights 28 Aug (26-688-00) and 10 Sep (26-692-00)
usage: python code/v2_eval.py NAME [NAME ...]  ->  out/v2/<NAME>/metrics.json, finals.npz, model.pkl; summary line per NAME.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json, os, shutil, sys
import numpy as np
import instrument_loop as L, selflearn as S, cpl_referee as C

L.OUT = "out/v2"; os.makedirs(L.OUT, exist_ok=True)
L.CURTAIN = dict(np.load(f"{C.OUT}/curtain.npz"))
L.GOES = json.load(open("data/goes18/fetched.json", encoding="utf-8"))
L.CLICKS = json.load(open(S.CLICK_FILE, encoding="utf-8"))["clicks"]
champ = json.load(open("out/instloop/champion.json", encoding="utf-8"))
VARIANTS = {
    "v1_repro": ({}, []),
    "fire": ({"fire_ctx": 1}, []),
    "fire_column": ({"fire_ctx": 1, "column_from_fire": 1}, []),
    "fire_column_water": ({"fire_ctx": 1, "column_from_fire": 1, "open_water": 1}, []),
    "column_pp": ({"fire_ctx": 1, "column_from_fire": 1, "open_water": 1, "column_per_pixel": 1}, []),   # Hades 2026-12-05
    "multi": ({"fire_ctx": 1, "column_from_fire": 1, "open_water": 1},
              [("f0828", "l1b_0828/MASTERL1B_*.hdf"), ("f0910", "l1b_0910/MASTERL1B_*.hdf")]),
}
for name in sys.argv[1:]:
    v2, extra = VARIANTS[name]
    S.V2 = {**dict(fire_ctx=0, column_from_fire=0, open_water=0, column_per_pixel=0), **v2}; S.EXTRA_FLIGHTS = extra
    m = L.run(dict(champ["cfg"]), name)
    bad = L.guard(m, champ)
    line = {"name": name, "V2": S.V2, "extra": [e[0] for e in extra], "cpl_even": m["cpl_even"], "cpl_odd": m["cpl_odd"],
            "champ_even": champ["cpl_even"], "champ_odd": champ["cpl_odd"], "even_per": m["cpl_even_per"], "odd_per": m["cpl_odd_per"],
            "goes": m["goes"], "guard_fail": bad}
    json.dump(line, open(f"{L.OUT}/{name}/summary.json", "w"), indent=1)
    print("V2EVAL", json.dumps(line), flush=True)
