import pm4py
import pandas as pd

# ── load logs ──────────────────────────────────────────────────────────────
sepsis = pm4py.read_xes(r"data\SepsisCases-EventLog.xes")
bpic   = pm4py.read_xes(r"data\DomesticDeclarations.xes")

sepsis_df = pm4py.convert_to_dataframe(sepsis)
bpic_df   = pm4py.convert_to_dataframe(bpic)

# ── sepsis ─────────────────────────────────────────────────────────────────
print("=" * 50)
print("SEPSIS")
print("=" * 50)
print(f"Shape: {sepsis_df.shape}")
print(f"\nColumns: {sepsis_df.columns.tolist()}")
print(f"\nActivities ({sepsis_df['concept:name'].nunique()}):")
print(sepsis_df["concept:name"].value_counts())
print(f"\nRoles (org:group) ({sepsis_df['org:group'].nunique()}):")
print(sepsis_df["org:group"].value_counts())
print(f"\nCases: {sepsis_df['case:concept:name'].nunique()}")
print(f"Null roles: {sepsis_df['org:group'].isna().sum()}")

# ── bpic 2020 ──────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("BPIC 2020 DOMESTIC DECLARATIONS")
print("=" * 50)
print(f"Shape: {bpic_df.shape}")
print(f"\nColumns: {bpic_df.columns.tolist()}")
print(f"\nActivities ({bpic_df['concept:name'].nunique()}):")
print(bpic_df["concept:name"].value_counts())

# figure out which column holds roles in bpic
role_candidates = [c for c in bpic_df.columns if any(
    x in c.lower() for x in ["org", "role", "resource", "group"]
)]
print(f"\nRole-related columns: {role_candidates}")
for col in role_candidates:
    print(f"\n  {col} ({bpic_df[col].nunique()} unique):")
    print(bpic_df[col].value_counts().head(10))

print(f"\nCases: {bpic_df['case:concept:name'].nunique()}")