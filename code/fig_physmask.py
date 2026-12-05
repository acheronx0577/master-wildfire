import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures  # archive pictures before overwriting (Hades: lose none)
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def stretch(a, lo=2, hi=98):
    v = np.nanpercentile(a, [lo, hi]); return np.clip((a - v[0]) / (v[1] - v[0] + 1e-9), 0, 1)

stem = sys.argv[1]; z0, z1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, None)
ph = np.load(stem + "_phys.npz"); m = np.load(stem + "_physmask.npy")[z0:z1]
rgb = np.dstack([stretch(ph[k][z0:z1]) for k in ["refl_B05", "refl_B03", "refl_B01"]]) ** 0.8
H, W = m.shape; ext = [0, W, z0 + H, z0]
X, Y = np.meshgrid(np.arange(W) + .5, np.arange(z0, z0 + H) + .5)
fig, ax = plt.subplots(1, 3, figsize=(18, 13), sharey=True)
ax[0].imshow(rgb, extent=ext, aspect="auto"); ax[0].set_title("True colour")
ax[1].imshow(rgb, extent=ext, aspect="auto")
for v, c in [(1, "orange"), (2, "cyan"), (3, "yellow"), (4, "red")]:
    if (m == v).any(): ax[1].contour(X, Y, (m == v).astype(float), [.5], colors=c, linewidths=.8)
ax[1].set_title("outlines: orange=column smoke  cyan=detached cloud\nyellow=veil (thin cloud)  red=fire")
cm = ListedColormap(["#222222", "#ff9900", "#33ddff", "#ffee55", "#ff2222"])
ax[2].imshow(m, cmap=cm, vmin=0, vmax=4, extent=ext, aspect="auto", interpolation="nearest")
ax[2].set_title("Physics-first classes (no model)")
plt.tight_layout(); out = f"{stem}_physmask_{z0}.png"; plt.savefig(out, dpi=70); print(out)
