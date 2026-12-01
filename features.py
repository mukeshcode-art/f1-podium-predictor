import pandas as pd

df = pd.read_csv("data/combined.csv")

def is_finished(status):
    return status == "Finished" or status.startswith("+") or status == "Lapped"

df["status"] = df["status"].fillna("Unknown")
df["finished"] = df["status"].apply(is_finished).astype(int)
df["dnf"] = 1 - df["finished"]
df["podium"] = (df["position"] <= 3).astype(int)
df["points_finish"] = (df["position"] <= 10).astype(int)

df["race_id"] = df["year"] * 100 + df["round"]
field_size = df.groupby("race_id")["driver"].transform("count")
df["grid"] = df["grid"].where(df["grid"] > 0, field_size)

df = df.sort_values(["race_id", "position"]).reset_index(drop=True)

def past_rolling(group, col, window, how="mean"):
    return group[col].transform(
        lambda s: getattr(s.shift(1).rolling(window, min_periods=1), how)()
    )

g = df.groupby("driver", group_keys=False)
df["driver_form_5"] = past_rolling(g, "position", 5)
df["driver_points_5"] = past_rolling(g, "points", 5, "sum")
df["driver_dnf_rate_10"] = past_rolling(g, "dnf", 10)
df["driver_experience"] = g.cumcount()
df["driver_track_avg"] = df.groupby(["driver", "circuit_id"])["position"].transform(
    lambda s: s.shift(1).expanding().mean()
)

team = (
    df.groupby(["race_id", "team"])
    .agg(team_pos=("position", "mean"), team_dnf=("dnf", "mean"))
    .reset_index()
    .sort_values("race_id")
)
tg = team.groupby("team", group_keys=False)
team["team_form_5"] = past_rolling(tg, "team_pos", 5)
team["team_dnf_rate_10"] = past_rolling(tg, "team_dnf", 10)
df = df.merge(team[["race_id", "team", "team_form_5", "team_dnf_rate_10"]], on=["race_id", "team"], how="left")

df["driver_form_5"] = df["driver_form_5"].fillna(12)
df["driver_points_5"] = df["driver_points_5"].fillna(0)
df["driver_dnf_rate_10"] = df["driver_dnf_rate_10"].fillna(0.15)
df["driver_track_avg"] = df["driver_track_avg"].fillna(df["driver_form_5"])
df["team_form_5"] = df["team_form_5"].fillna(12)
df["team_dnf_rate_10"] = df["team_dnf_rate_10"].fillna(0.15)

print(df[df["driver"] == "max_verstappen"][
    ["year", "round", "position", "driver_form_5", "driver_points_5", "team_form_5"]
].head(8))

df.to_csv("data/dataset.csv", index=False)
print("Saved data/dataset.csv", df.shape)