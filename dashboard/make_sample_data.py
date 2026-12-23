"""Creates FAKE files so the dashboard runs before the real ones arrive."""
from pathlib import Path
import random
import pandas as pd

out = Path(__file__).resolve().parent.parent / "outputs"
out.mkdir(exist_ok=True)
if any((out / f).exists() for f in ["activity.csv", "energy.csv", "clusters.csv"]):
    raise SystemExit("outputs/ already has CSV files. Delete them first to make new samples.")

random.seed(1)
acts = ["Walking", "Sitting", "Standing", "Lying"]
mets = {"Walking": 3.5, "Sitting": 1.3, "Standing": 1.8, "Lying": 1.0}
activity, energy, clusters = [], [], []
for s in range(1, 6):
    w = 0
    for a in acts:
        n = random.randint(40, 160)
        for _ in range(n):
            activity.append((s, w, a, round(random.uniform(0.5, 1.0), 2)))
            w += 1
        mins = n * 1.28 / 60
        energy.append((s, a, round(mins, 2), round(mets[a] * 65 * mins / 60, 1)))
    clusters.append((s, random.choice(["Mostly sedentary", "Mixed", "Active"])))

pd.DataFrame(activity, columns=["subject_id", "window_id", "activity", "confidence"]).to_csv(out / "activity.csv", index=False)
pd.DataFrame(energy, columns=["subject_id", "activity", "duration_min", "energy_kcal"]).to_csv(out / "energy.csv", index=False)
pd.DataFrame(clusters, columns=["subject_id", "cluster_name"]).to_csv(out / "clusters.csv", index=False)
(out / "SAMPLE_DATA").write_text("Delete this file once all three CSVs are real.\n")
print("Sample files written to", out)
