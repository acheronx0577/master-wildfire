"""Build dated v2 of Hades's click labels. The v1 file is never modified.

Decision (Hades, 2026-12-03, this session; consistent with the 10:26 AM PT call):
the fire-connected column, turret tops included, is SMOKE, so the 8 CLOUD clicks on it become SMOKE.
Usage: python code/make_labels_v2.py labels/hades_labels_1126pm.json
Writes labels/hades_labels_v2_2026-12-03.json and prints each change for review.
"""
import sys, json, hashlib, copy, os

src = sys.argv[1]
raw = open(src, "rb").read()
v1 = json.loads(raw)
labels = v1["labels"] if isinstance(v1, dict) and "labels" in v1 else v1
assert len(labels) == 52, f"expected 52 clicks, got {len(labels)}"
cloud = [l for l in labels if l["label"] == "CLOUD"]
assert len(cloud) == 8, f"expected 8 CLOUD clicks, got {len(cloud)}; stop and ask Hades"

v2_labels = copy.deepcopy(labels)
changes = []
for l in v2_labels:
    if l["label"] == "CLOUD":
        changes.append({"id": l["id"], "row": l["row"], "col": l["col"], "from": "CLOUD", "to": "SMOKE"})
        l["label"] = "SMOKE"; l["relabel_reason"] = "column-is-smoke (Hades 2026-12-03)"

out = {
    "schema": "master-fire/labels/v2",
    "date": "2026-12-03",
    "derived_from": {"file": os.path.basename(src), "sha256": hashlib.sha256(raw).hexdigest()},
    "decision": "Hades 2026-12-03: the fire-connected column, turret tops included, is SMOKE. All 8 v1 CLOUD clicks sit on that column and are relabelled SMOKE. v1 is kept unchanged.",
    "changes": changes,
    "labels": v2_labels,
}
os.makedirs("labels", exist_ok=True)
dst = "labels/hades_labels_v2_2026-12-03.json"
json.dump(out, open(dst, "w"), indent=1)
counts = {}
for l in v2_labels: counts[l["label"]] = counts.get(l["label"], 0) + 1
print(dst, counts); [print(c) for c in changes]
