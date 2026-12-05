"""Before/after pictures for the per-pixel column rule (2026-12-05).
usage: python code/fig_column_pp.py OUT_PNG "TITLE" BEFORE_DIR:AFTER_DIR:TRACK [...]
Orange = column smoke, cyan = detached cloud, red = fire; the dashed line is COLUMN_RADIUS_PX from fire."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi
import selflearn as S

OUT, TITLE, items = sys.argv[1], sys.argv[2], [a.split(":") for a in sys.argv[3:]]
cm = ListedColormap(["#000", "#ff2222", "#ffee55", "#d9b26f", "#2e9e3c", "#1e5aff", "#ff9900", "#33ddff"])
fig, ax = plt.subplots(2, len(items), figsize=(3.2 * len(items), 9), squeeze=False)
for j, (bd, ad, t) in enumerate(items):
    for i, (d, lab) in enumerate(((bd, "per body (v2)"), (ad, "per pixel"))):
        c = np.load(f"{d}/t{t}_classes.npz")["classes"]; s = max(1, c.shape[0] // 1200)
        ax[i, j].imshow(c[::s, ::s], cmap=cm, vmin=0, vmax=7, interpolation="nearest", aspect="auto")
        hot = ndi.binary_dilation(c == 1, iterations=5)
        if hot.any():
            ax[i, j].contour((ndi.distance_transform_edt(~hot) <= S.COLUMN_RADIUS_PX)[::s, ::s], [0.5], colors="w", linewidths=0.8, linestyles="--")
        ax[i, j].set_title(f"{bd.rstrip('/').split('/')[-1]} t{t}\n{lab}: column {int((c == 6).sum()):,} px", fontsize=8)
        ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
fig.suptitle(TITLE + "\norange = column smoke, cyan = detached cloud, red = fire, dashed = 200 px from fire", fontsize=10)
fig.tight_layout(); fig.savefig(OUT, dpi=110); print(OUT)
