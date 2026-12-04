"""Column rule 'fire-connected' test (2026-12-04): hot = BT11 > 320 K (dilated 5) vs hot = fire_mask (dilated 5).
Recomputes only classes 6/7 from saved maps (top = 6 or 7 before fire override), using bands 3.9 and 11 um from the L1B.
usage: python code/check_hot_rule.py MAPS_DIR "L1B_GLOB"  -> per track: % of cloud tops that change class."""
import glob, os, sys, numpy as np
from pyhdf import SD
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import selflearn as S
MAPS, PAT = sys.argv[1], sys.argv[2]; tot = [0, 0, 0]
for f in sorted(glob.glob(PAT)):
    t = os.path.basename(f).split("_")[2]; fin = np.load(f"{MAPS}/t{t}_classes.npz")["classes"]
    sd = SD.SD(f); r = sd.select("CalibratedData"); at = r.attributes(full=1); sc = np.asarray(at["scale_factor"][0], np.float32)
    lam = np.asarray(sd.select("EffectiveCentralWavelength_IR_bands").get(), np.float32)
    b = {k: S.planck_bt(r.get(start=(0, k, 0), count=(fin.shape[0], 1, fin.shape[1]))[:, 0, :].astype(np.float32) * sc[k], lam[k]) for k in (30, 47)}
    bb = np.zeros((48,) + fin.shape, np.float32); bb[30], bb[47] = b[30], b[47]
    hot_old = ndi.binary_dilation(b[47] > 320, iterations=5)
    hot_new = ndi.binary_dilation((b[47] > 320) & (b[30] - b[47] > 10), iterations=5)   # variant B: only drop sun-heated ground
    top = np.isin(fin, [6, 7]); pred = np.where(top, 1, 4).astype(np.uint8)
    a, c = S.apply_rule(pred, hot_old), S.apply_rule(pred, hot_new)
    ch = int((a[top] != c[top]).sum()); col_old = int((a == 6).sum()); col_new = int((c == 6).sum())
    tot[0] += ch; tot[1] += int(top.sum()); tot[2] += col_old - col_new
    print(t, f"cloud-top px {int(top.sum())}, change {ch}, column smoke {col_old} -> {col_new}", flush=True)
print("TOTAL changed", tot[0], "of", tot[1], f"({100 * tot[0] / max(tot[1], 1):.2f} %)")
