"""Write full-resolution layer PNGs + lat/lon tables for the click labeler (labeler/).

Every image is on the raw swath grid (scan line x pixel), so a click maps to the instrument pixel exactly.
Layers per track: true colour, BT 11.2um, refl 1.93um, physics-mask outlines (transparent overlay).
"""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi

def stretch(a, lo=2, hi=98):
    v = np.nanpercentile(a, [lo, hi]); return np.clip((a - v[0]) / (v[1] - v[0] + 1e-9), 0, 1)

meta = {}
for t in ["09", "13", "18"]:
    ph = np.load(f"out/t{t}_phys.npz"); m = np.load(f"out/t{t}_physmask.npy")
    rgb = np.dstack([stretch(ph[k]) for k in ["refl_B05", "refl_B03", "refl_B01"]]) ** 0.8
    plt.imsave(f"labeler/t{t}_rgb.png", rgb)
    v = np.nanpercentile(ph["bt_B48"], [1, 99]); plt.imsave(f"labeler/t{t}_bt11.png", ph["bt_B48"], cmap="RdYlBu_r", vmin=v[0], vmax=v[1])
    plt.imsave(f"labeler/t{t}_r193.png", ph["refl_B18"], cmap="gray", vmin=0, vmax=np.nanpercentile(ph["refl_B18"], 99.5))
    ov = np.zeros(m.shape + (4,))
    for val, col in [(1, (1, .6, 0)), (2, (.2, .87, 1)), (3, (1, .93, .33)), (4, (1, .13, .13))]:
        k = m == val; edge = k & ~ndi.binary_erosion(k)
        ov[edge] = (*col, 1)
    plt.imsave(f"labeler/t{t}_mask.png", ov)
    np.savez_compressed(f"labeler/t{t}_latlon.npz", lat=ph["lat"], lon=ph["lon"])
    meta[t] = {"lines": int(m.shape[0]), "px": int(m.shape[1])}
json.dump(meta, open("labeler/tracks.json", "w")); print(meta)
