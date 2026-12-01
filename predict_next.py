import argparse

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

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
parser.add_argument("--race", required=True)
parser.add_argument("--grid", default=None)
parser.add_argument("--target", default="podium", choices=["podium", "points_finish", "dnf"])
args = parser.parse_args()

df = pd.read_csv("data/dataset.csv")

past_at_track = df[df["race_name"].str.contains(args.race, case=False)]
if past_at_track.empty:
    raise SystemExit(f"No past race found matching '{args.race}'")
circuit = past_at_track["circuit_id"].iloc[-1]
race_name = past_at_track["race_name"].iloc[-1]

latest = df[df["race_id"] == df["race_id"].max()]
lineup = latest[["driver", "code", "team"]].drop_duplicates("driver")

rows = []
for _, d in lineup.iterrows():
    hist = df[df["driver"] == d["driver"]].sort_values("race_id")
    team_hist = (
        df[df["team"] == d["team"]]
        .groupby("race_id")
        .agg(pos=("position", "mean"), dnf=("dnf", "mean"))
        .sort_index()
    )
    at_track = hist[hist["circuit_id"] == circuit]
    form = hist["position"].tail(5).mean()
    rows.append({
        "driver": d["driver"],
        "code": d["code"],
        "team": d["team"],
        "expected_grid": hist["grid"].tail(5).mean(),
        "driver_form_5": form,
        "driver_points_5": hist["points"].tail(5).sum(),
        "driver_dnf_rate_10": hist["dnf"].tail(10).mean(),
        "driver_experience": len(hist),
        "driver_track_avg": at_track["position"].mean() if len(at_track) else form,
        "team_form_5": team_hist["pos"].tail(5).mean(),
        "team_dnf_rate_10": team_hist["dnf"].tail(10).mean(),
    })
nxt = pd.DataFrame(rows)

if args.grid:
    order = [c.strip().upper() for c in args.grid.split(",")]
    nxt["grid"] = nxt["code"].str.upper().apply(lambda c: order.index(c) + 1 if c in order else len(order) + 1)
    grid_note = "real grid"
else:
    nxt["grid"] = nxt["expected_grid"].rank(method="first").astype(int)
    grid_note = "estimated grid (avg of last 5 starts)"

model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)
model.fit(df[FEATURES], df[args.target])
nxt["chance"] = model.predict_proba(nxt[FEATURES])[:, 1]
nxt = nxt.sort_values("chance", ascending=False)

print(f"\n{race_name} prediction | {args.target} | {grid_note}\n")
out = nxt[["code", "team", "grid", "driver_form_5", "chance"]].copy()
out["driver_form_5"] = out["driver_form_5"].round(1)
out["chance"] = (out["chance"] * 100).round(1).astype(str) + "%"
print(out.to_string(index=False))