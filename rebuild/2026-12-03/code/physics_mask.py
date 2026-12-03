"""Physics-first cloud / column / veil mask from raw L1B rasters (no model, no labels).

  fire     : BT11 > 330 K                    (hot pixels; FIRE product itself stays frozen to official v0)
  cloudy   : refl1.93 > R18  OR  BT11 < T11  (water-vapour band sees only elevated tops; 11um sees cold tops)
  column   : cloudy component touching fire (dilated D px)  -> SMOKE per Hades's rule
  veil     : remaining cloudy pixels that are thin: BT11 >= T_THIN and refl1.93 < R_THICK
  cloud    : remaining cloudy pixels (detached, opaque)
Thresholds are fixed constants (from track-09 box medians), so they are testable on other tracks untouched.
"""
import sys, json, numpy as np
from scipy import ndimage as ndi
R18, T11, BTD_THIN, T_VEIL, FIRE_K, D = 0.016, 280.0, 1.5, 292.0, 330.0, 15

def classify(ph):
    bt = ph["bt_B48"]; bt_s = ndi.median_filter(bt, 3); r18 = ndi.median_filter(ph["refl_B18"], 3)
    btd = ndi.median_filter(bt - ph["bt_B49"], 5)
    fire = bt > FIRE_K
    opaque = ndi.binary_opening((bt_s < T11) & ~fire, iterations=1)          # cold tops: smoke is warm at 11um
    lab, n = ndi.label(opaque, structure=np.ones((3, 3)))
    touch = np.unique(lab[ndi.binary_dilation(fire, iterations=D) & opaque])
    column = np.isin(lab, touch[touch > 0])
    cloud = opaque & ~column
    thin = (btd > BTD_THIN) & (r18 > R18) & (bt_s < T_VEIL) & ~opaque & ~fire  # split-window thin cloud
    veil = ndi.binary_opening(thin, iterations=1)
    out = np.zeros(bt.shape, np.uint8)  # 0 other, 1 column-smoke, 2 cloud, 3 veil, 4 fire
    out[column] = 1; out[cloud] = 2; out[veil] = 3; out[fire] = 4
    return out

if __name__ == "__main__":
    stem = sys.argv[1]; ph = np.load(stem + "_phys.npz"); m = classify(ph)
    np.save(stem + "_physmask.npy", m)
    s = {k: round(float((m == v).mean()), 4) for k, v in [("column", 1), ("cloud", 2), ("veil", 3), ("fire", 4)]}
    s["params"] = dict(R18=R18, T11=T11, BTD_THIN=BTD_THIN, T_VEIL=T_VEIL, FIRE_K=FIRE_K, D=D)
    json.dump(s, open(stem + "_physmask.json", "w"), indent=1); print(s)
