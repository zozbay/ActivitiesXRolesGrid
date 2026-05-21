import pm4py
import pandas as pd
import numpy as np

# ── 1. load ────────────────────────────────────────────────────────────────
df = pm4py.convert_to_dataframe(pm4py.read_xes(r"data\SepsisCases-EventLog.xes"))

# ── 2. keep only what we need for analysis ──────────────────────────────────────────────
df = df[["case:concept:name", "concept:name", "org:group", "time:timestamp"]].copy()
df.columns = ["case_id", "activity", "role", "timestamp"]

# ── 3. filter lifecycle ───────────────────────────────────────────────────
if "lifecycle:transition" in df.columns:
    print("Lifecycle values:", df["lifecycle:transition"].value_counts().to_dict())
    df = df[df["lifecycle:transition"] == "complete"]

# ── 4. clean ───────────────────────────────────────────────────────────────
df = df.dropna(subset=["activity", "role"])

min_events = 10
role_counts = df["role"].value_counts()
activity_counts = df["activity"].value_counts()
df = df[df["role"].isin(role_counts[role_counts >= min_events].index)]
df = df[df["activity"].isin(activity_counts[activity_counts >= min_events].index)]
df = df[df["role"] != "?"]

# ── 4b. compute relative time per event (seconds from case start) ───────────
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
case_start = df.groupby("case_id")["timestamp"].min().rename("case_start")
df = df.join(case_start, on="case_id")
df["rel_time"] = (df["timestamp"] - df["case_start"]).dt.total_seconds()

# ── 5. sort activities by mean relative time ───────────────────────────────
activity_order = (
    df.groupby("activity")["rel_time"]
    .mean()
    .sort_values()
    .index.tolist()
)

# ── 6. sort roles by mean relative time ───────────────────────────────────
role_order = (
    df.groupby("role")["rel_time"]
    .mean()
    .sort_values()
    .index.tolist()
)

# ── 7. build cell frequency matrix ─────────────────────────────────────────
freq = (
    df.groupby(["activity", "role"])
    .size()
    .unstack(fill_value=0)
    .reindex(index=activity_order, columns=role_order, fill_value=0)
)

# ── 8. build per-case paths ────────────────────────────────────────────────
act_idx  = {a: i for i, a in enumerate(activity_order)}
role_idx = {r: i for i, r in enumerate(role_order)}

def build_path(case_df):
    case_df = case_df.sort_values("timestamp")
    coords = [
        (act_idx[row.activity], role_idx[row.role])
        for row in case_df.itertuples()
        if row.activity in act_idx and row.role in role_idx
    ]
    return coords

paths = (
    df.groupby("case_id")
    .apply(build_path)
    .tolist()
)

# ── 9. sanity check ────────────────────────────────────────────────────────
print("Activity order:")
for i, a in enumerate(activity_order):
    print(f"  {i:2d}  {a}")

print("\nRole order:")
for i, r in enumerate(role_order):
    print(f"  {i:2d}  {r}")

print(f"\nFrequency matrix shape: {freq.shape}")
print(f"\nTotal paths: {len(paths)}")
print(f"Avg path length: {np.mean([len(p) for p in paths]):.1f} events")
print(f"Example path (first case): {paths[0]}")