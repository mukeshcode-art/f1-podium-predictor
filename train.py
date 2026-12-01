import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "grid",
    "driver_form_5",
    "driver_points_5",
    "driver_dnf_rate_10",
    "driver_experience",
    "driver_track_avg",
    "team_form_5",
    "team_dnf_rate_10",
]

parser = argparse.ArgumentParser()
parser.add_argument("--target", default="podium", choices=["podium", "points_finish", "dnf"])
parser.add_argument("--test-year", type=int, default=2025)
args = parser.parse_args()

TARGET = args.target
K = {"podium": 3, "points_finish": 10}.get(TARGET)

df = pd.read_csv("data/dataset.csv")
train = df[df["year"] < args.test_year]
test = df[df["year"] == args.test_year].copy()
print(f"Target: {TARGET} | Train: {len(train)} rows | Test {args.test_year}: {len(test)} rows\n")

def top_k_hit_rate(data, score_col, k):
    hits = []
    for _, race in data.groupby("race_id"):
        hits.append(race.nlargest(k, score_col)[TARGET].sum() / k)
    return np.mean(hits)

def evaluate(name, scores, probs):
    row = {
        "model": name,
        "roc_auc": roc_auc_score(test[TARGET], scores),
        "pr_auc": average_precision_score(test[TARGET], scores),
        "brier": brier_score_loss(test[TARGET], probs),
    }
    if K:
        row[f"top{K}_hit_rate"] = top_k_hit_rate(test.assign(s=scores), "s", K)
    return row

if TARGET == "dnf":
    base_scores = test["team_dnf_rate_10"]
    base_probs = test["team_dnf_rate_10"]
else:
    base_scores = -test["grid"]
    base_probs = (test["grid"] <= K).astype(float)

results = [evaluate("baseline", base_scores, base_probs)]

models = {
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1),
}

for name, model in models.items():
    model.fit(train[FEATURES], train[TARGET])
    probs = model.predict_proba(test[FEATURES])[:, 1]
    results.append(evaluate(name, probs, probs))

table = pd.DataFrame(results).set_index("model").round(3)
print(table)

Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
table.to_csv(f"results/metrics_{TARGET}_{args.test_year}.csv")

best = table.drop("baseline")["roc_auc"].idxmax()
joblib.dump({"model": models[best], "features": FEATURES, "name": best}, f"models/{TARGET}_model.joblib")
print(f"\nBest model: {best} -> saved to models/{TARGET}_model.joblib")

importance = pd.Series(models["random_forest"].feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 4))
importance.plot.barh(ax=ax, color="#e10600")
ax.set_title(f"Feature importance - {TARGET}")
ax.set_xlabel("Importance")
fig.tight_layout()
fig.savefig(f"results/feature_importance_{TARGET}.png", dpi=150)
print(f"Chart saved to results/feature_importance_{TARGET}.png")