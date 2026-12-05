"""Zoom: true colour with outlines of (a) thermal cold mask, (b) best fine-cluster naming; plus BT11 and 1.93um."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures  # archive pictures before overwriting (Hades: lose none)
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

def stretch(a, lo=2, hi=98):
    v = np.nanpercentile(a, [lo, hi]); return np.clip((a - v[0]) / (v[1] - v[0] + 1e-9), 0, 1)

stem, r0, r1, z0, z1 = sys.argv[1], *map(int, sys.argv[2:6])
ph = np.load(stem + "_phys.npz")
cold = np.load(f"{stem}_cold_{r0}_{r1}.npy"); orc = np.load(f"{stem}_oracle_fine_{r0}_{r1}.npy")
s = slice(z0, z1); sc = slice(z0 - r0, z1 - r0)
rgb = np.dstack([stretch(ph[k][s]) for k in ["refl_B05", "refl_B03", "refl_B01"]]) ** 0.8
fig, ax = plt.subplots(1, 4, figsize=(22, 12), sharey=True)
ext = [0, rgb.shape[1], z1, z0]
ax[0].imshow(rgb, extent=ext, aspect="auto"); ax[0].set_title("True colour")
ax[1].imshow(rgb, extent=ext, aspect="auto")
X, Y = np.meshgrid(np.arange(rgb.shape[1]) + 0.5, np.arange(z0, z1) + 0.5)
ax[1].contour(X, Y, cold[sc].astype(float), [0.5], colors="cyan", linewidths=0.8)
ax[1].contour(X, Y, orc[sc].astype(float), [0.5], colors="magenta", linewidths=0.8)
ax[1].set_title("cyan = BT11 cold mask (raw physics)\nmagenta = best possible fine-cluster naming")
v = np.nanpercentile(ph["bt_B48"][s], [1, 99])
h = ax[2].imshow(ph["bt_B48"][s], cmap="RdYlBu_r", vmin=v[0], vmax=v[1], extent=ext, aspect="auto"); plt.colorbar(h, ax=ax[2], fraction=0.04)
ax[2].set_title("BT 11.22 um (K)")
r = ph["refl_B18"][s]; h = ax[3].imshow(r, cmap="gray", vmin=0, vmax=np.nanpercentile(r, 99.5), extent=ext, aspect="auto")
plt.colorbar(h, ax=ax[3], fraction=0.04); ax[3].set_title("Refl 1.93 um (water-vapour band)")
plt.tight_layout(); out = f"{stem}_zoom_{z0}_{z1}.png"; plt.savefig(out, dpi=75); print(out)
