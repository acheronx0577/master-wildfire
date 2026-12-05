"""Progress chart (2026-12-04): instrument-loop rounds and lidar agreement before/now. Writes out/progress/progress_2026-12-04.png."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

seen = {}
for line in open("out/instloop/log.jsonl", encoding="utf-8"):
    d = json.loads(line); seen[d["tag"]] = d                      # restarts re-used tags; keep the last
rows = sorted(seen.values(), key=lambda d: d["it"])
x = [d["it"] for d in rows]; ev = [d["cpl_even"] for d in rows]; od = [d["cpl_odd"] for d in rows]
champ, best = [], None
for d in rows:
    if d["decision"] in ("BASELINE", "ACCEPT"): best = d
    champ.append(best["cpl_even"])
fig, ax = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.4, 1]})
ax[0].plot(x, ev, "o", color="#3b6fd4", label="lidar agreement, steering passes (each try)")
ax[0].plot(x, od, "s", color="#e08a1e", ms=5, label="lidar agreement, hidden test passes (each try)")
ax[0].step(x, champ, where="post", color="#2e9e3c", lw=2.5, label="champion (kept model)")
lab = {0: "start", 1: "no clicks", 3: "haze cut 0.03", 4: "haze cut 0.025", 5: "cloud rule (loose):\nfailed GOES check",
       6: "cloud rule (strict):\nACCEPTED", 11: "clicks back in", 12: "cloud rule off"}
for d in rows:
    if d["it"] in lab: ax[0].annotate(lab[d["it"]], (d["it"], d["cpl_even"]), textcoords="offset points", xytext=(4, 8), fontsize=8)
ax[0].set_ylim(54, 80); ax[0].set_xlabel("loop round"); ax[0].set_ylabel("% agreement with CPL lidar (balanced)")
ax[0].legend(loc="lower right", fontsize=9); ax[0].grid(alpha=.3); ax[0].set_title("Self-training loop graded by the lidar, 3-4 Dec")
with open("out/cpl/cpl_score_instloop.json", encoding="utf-8") as f: now = json.load(f)
cats = ["thin cloud", "smoke", "clear", "overall"]; old = [27, 72, 90, 59.2]
new = [now["per_cpl_class"]["cloud"]["agree_%"], now["per_cpl_class"]["aerosol"]["agree_%"], now["per_cpl_class"]["clear"]["agree_%"], now["agree_%"]]
i = np.arange(4)
ax[1].bar(i - .2, old, .4, color="#b0b0b0", label="before (3 Dec)"); ax[1].bar(i + .2, new, .4, color="#2e9e3c", label="now")
for k in i:
    ax[1].text(k - .2, old[k] + 1, f"{old[k]:.0f}", ha="center", fontsize=9); ax[1].text(k + .2, new[k] + 1, f"{new[k]:.0f}", ha="center", fontsize=9)
ax[1].set_xticks(i, cats); ax[1].set_ylim(0, 105); ax[1].set_ylabel("% agreement with lidar, all passes"); ax[1].legend()
ax[1].set_title("What the lidar says the model gets right")
plt.tight_layout(); os.makedirs("out/progress", exist_ok=True); plt.savefig("out/progress/progress_2026-12-04.png", dpi=80)
