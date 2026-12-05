"""Per-pixel column rule (Hades 2026-12-05) applied to saved v2 class maps, without re-running the model.
Exact: v2 maps keep fire (class 1) = the v2 fire mask, and the rule's 'hot' = that mask dilated 5 px, so
column (6) pixels farther than COLUMN_RADIUS_PX from it become detached cloud (7); nothing else changes.
(Not exact where low-sun class-0 pixels hide fire-mask pixels: there the rule may move slightly more column to detached.
 Of the flights used here only 20 Aug has class 0, 27 % of it.)
usage: python code/column_pp_apply.py SRC_DIR DST_DIR   ->  DST_DIR/tNN_classes.npz, column_pp.json
"""
import glob, json, os, shutil, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import selflearn as S

SRC, DST = sys.argv[1:3]; os.makedirs(DST, exist_ok=True); res = {}
for f in sorted(glob.glob(f"{SRC}/t*_classes.npz")):
    d = dict(np.load(f)); c = d["classes"]
    hot = ndi.binary_dilation(c == 1, iterations=5)
    far = ndi.distance_transform_edt(~hot) > S.COLUMN_RADIUS_PX if hot.any() else np.ones(c.shape, bool)
    move = (c == 6) & far
    n6 = int((c == 6).sum()); c = c.copy(); c[move] = 7; d["classes"] = c
    np.savez_compressed(f"{DST}/{os.path.basename(f)}", **d)
    res[os.path.basename(f)[1:3]] = {"column_px_before": n6, "column_px_after": int((c == 6).sum()), "moved_to_detached": int(move.sum())}
for g in ("summary.json",):
    if os.path.exists(f"{SRC}/{g}"): shutil.copy(f"{SRC}/{g}", f"{DST}/source_{g}")
tot = {k: sum(v[k] for v in res.values()) for k in ("column_px_before", "column_px_after", "moved_to_detached")}
json.dump({"source": SRC, "total": tot, "per_track": res}, open(f"{DST}/column_pp.json", "w"), indent=1)
print(SRC, "->", DST, tot, flush=True)
