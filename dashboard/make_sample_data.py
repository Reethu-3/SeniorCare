"""Generate twelve entirely synthetic demonstration profiles."""
from pathlib import Path
import random

import pandas as pd

out = Path(__file__).resolve().parent.parent / "outputs"
out.mkdir(exist_ok=True)
if any((out / f).exists() for f in ["activity.csv", "energy.csv", "clusters.csv"]):
    raise SystemExit("Sample files already exist. Remove generated demo files before regenerating.")

rng = random.Random(42)
acts = ["Walking", "Sitting", "Standing", "Lying"]
mets = {"Walking": 3.5, "Sitting": 1.3, "Standing": 1.8, "Lying": 1.0}
# Synthetic window counts for walking, sitting, standing and lying.
patterns = [
    (170, 90, 110, 65), (130, 130, 95, 85), (75, 180, 65, 115),
    (210, 80, 125, 60), (105, 150, 100, 90), (55, 190, 60, 140),
    (155, 115, 120, 70), (90, 160, 85, 105), (190, 95, 115, 65),
    (65, 175, 70, 130), (120, 125, 110, 95), (145, 110, 100, 80),
]
activity, energy, clusters = [], [], []
for person, counts in enumerate(patterns, 1):
    window = 0
    for act, base in zip(acts, counts):
        count = base + rng.randint(-5, 5)
        for _ in range(count):
            activity.append((person, window, act, round(rng.uniform(.65, .99), 2)))
            window += 1
        minutes = count * 1.28 / 60
        energy.append((person, act, round(minutes, 2), round(mets[act] * 65 * minutes / 60, 1)))
    share = counts[0] / sum(counts)
    profile = "Active" if share >= .37 else "Mostly sedentary" if share < .2 else "Mixed"
    clusters.append((person, profile))

pd.DataFrame(activity, columns=["subject_id", "window_id", "activity", "confidence"]).to_csv(out / "activity.csv", index=False)
pd.DataFrame(energy, columns=["subject_id", "activity", "duration_min", "energy_kcal"]).to_csv(out / "energy.csv", index=False)
pd.DataFrame(clusters, columns=["subject_id", "cluster_name"]).to_csv(out / "clusters.csv", index=False)
(out / "SAMPLE_DATA").write_text("All profiles and movement data are synthetic.\n")
print("Generated 12 synthetic profiles.")
