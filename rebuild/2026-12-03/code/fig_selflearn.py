"""Held-out figure: true colour | physics auto-labels (teacher) | self-learned model final map | outlines on true colour."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures  # archive pictures before overwriting (Hades: lose none)
import sys, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def stretch(a, lo=2, hi=98):
    v = np.nanpercentile(a, [lo, hi]); return np.clip((a - v[0]) / (v[1] - v[0] + 1e-9), 0, 1)

t = sys.argv[1]; z0, z1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, None)
ph = np.load(f"out/t{t}_phys.npz") if glob.glob(f"out/t{t}_phys.npz") else None
d = np.load(f"out/selflearn/t{t}_pred.npz"); fin = d["final"][z0:z1]; lab = d["autolab"][z0:z1]; conf = d["conf"][z0:z1].astype(float)
if ph is None:
    sys.path.insert(0, "code"); import selflearn as S
    b, *_ = S.load(glob.glob(f"l1b/MASTERL1B_2668100_{t}_*.hdf")[0]); r, g, bl = b[4], b[2], b[0]
else:
    r, g, bl = ph["refl_B05"], ph["refl_B03"], ph["refl_B01"]
rgb = np.dstack([stretch(x[z0:z1]) for x in (r, g, bl)]) ** 0.8
H, W = fin.shape; ext = [0, W, z0 + H, z0]
X, Y = np.meshgrid(np.arange(W) + .5, np.arange(z0, z0 + H) + .5)
# final codes: 2 veil, 3 smoke, 4 land, 5 water, 6 column smoke, 7 detached cloud
cm_fin = ListedColormap(["#000000", "#000000", "#ffee55", "#d9b26f", "#2e9e3c", "#1e5aff", "#ff9900", "#33ddff"])
cm_lab = ListedColormap(["#222222", "#ffffff", "#ffee55", "#d9b26f", "#2e9e3c", "#1e5aff"])
fig, ax = plt.subplots(1, 4, figsize=(24, 13), sharey=True)
ax[0].imshow(rgb, extent=ext, aspect="auto"); ax[0].set_title(f"track {t} true colour (HELD OUT)")
ax[1].imshow(lab, cmap=cm_lab, vmin=0, vmax=5, extent=ext, aspect="auto", interpolation="nearest")
ax[1].set_title("teacher: physics auto-labels\n(dark = not labelled, model decides)")
ax[2].imshow(fin, cmap=cm_fin, vmin=0, vmax=7, extent=ext, aspect="auto", interpolation="nearest")
ax[2].set_title("self-learned model + column rule\norange column smoke, cyan cloud, yellow veil,\ntan smoke, green land, blue water")
ax[3].imshow(rgb, extent=ext, aspect="auto")
for v, c in [(6, "orange"), (7, "cyan"), (2, "yellow")]:
    if (fin == v).any(): ax[3].contour(X, Y, (fin == v).astype(float), [.5], colors=c, linewidths=.8)
ax[3].contour(X, Y, conf, [0.6], colors="magenta", linewidths=.4)
ax[3].set_title("outlines on true colour\n(magenta = model confidence < 0.6)")
plt.tight_layout(); out = f"out/selflearn/t{t}_heldout_{z0}.png"; plt.savefig(out, dpi=65); print(out)
