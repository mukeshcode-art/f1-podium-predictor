import pandas as pd

def load(name):
    return pd.read_csv(f"data/{name}.csv", na_values=["\\N"])

results = load("results")
races = load("races")
drivers = load("drivers")
constructors = load("constructors")
status = load("status")

df = results.merge(
    races[["raceId", "year", "round", "name", "circuitId"]],
    on="raceId",
)

df = df.merge(
    drivers[["driverId", "driverRef", "code"]],
    on="driverId",
)

df = df.merge(
    constructors[["constructorId", "constructorRef"]],
    on="constructorId",
)

df = df.merge(status, on="statusId", how="left")

df = df[df["year"] >= 2018]

df = df[[
    "year", "round", "name", "circuitId",
    "driverRef", "code", "constructorRef",
    "grid", "positionOrder", "points", "status",
]].rename(columns={
    "name": "race_name",
    "circuitId": "circuit_id",
    "driverRef": "driver",
    "constructorRef": "team",
    "positionOrder": "position",
})

df = df.sort_values(["year", "round", "position"]).reset_index(drop=True)

print(df.shape)
print(df.head(10))

df.to_csv("data/combined.csv", index=False)
print("Saved data/combined.csv")