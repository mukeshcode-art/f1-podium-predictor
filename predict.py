import argparse

import joblib
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--year", type=int, required=True)
parser.add_argument("--round", type=int, required=True)
parser.add_argument("--target", default="podium")
args = parser.parse_args()

bundle = joblib.load(f"models/{args.target}_model.joblib")
df = pd.read_csv("data/dataset.csv")
race = df[(df["year"] == args.year) & (df["round"] == args.round)].copy()

if race.empty:
    raise SystemExit("Race not found")

race["chance"] = bundle["model"].predict_proba(race[bundle["features"]])[:, 1]
race = race.sort_values("chance", ascending=False)

print(f"\n{race['race_name'].iloc[0]} {args.year} | {args.target} | model: {bundle['name']}\n")
out = race[["code", "team", "grid", "chance", "position", "status"]].copy()
out["chance"] = (out["chance"] * 100).round(1).astype(str) + "%"
print(out.rename(columns={"position": "actual"}).to_string(index=False))