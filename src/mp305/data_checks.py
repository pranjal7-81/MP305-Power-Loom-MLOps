
import pandas as pd

# Load original training data
df = pd.read_csv("data/train.csv")

print("========== DATA OVERVIEW ==========")
print("Shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

# 1. DUPLICATE ROWS
print("\n========== DUPLICATES ==========")
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate record IDs:", df["record_id"].duplicated().sum())

# 2. SENTINEL VALUES
print("\n========== NUMERIC VALUE COUNTS ==========")
for col in df.select_dtypes(include="number").columns:
    print(f"\n{col}")
    print(df[col].value_counts().head(10))

# 3. UNIT MIXUP
print("\n========== NUMERIC SUMMARY BY SHED ==========")
numeric_cols = df.select_dtypes(include="number").columns

print(
    df.groupby("shed")[numeric_cols]
    .agg(["min", "mean", "max"])
    .round(2)
)

# 4. TARGET TYPOS
print("\n========== TARGET OUTLIERS ==========")
print(
    df.nlargest(20, "metres_per_shift")[
        ["date", "shed", "metres_per_shift"]
    ]
)

# 5. SPELLING VARIANTS
print("\n========== CATEGORICAL VALUES ==========")
for col in ["fabric", "shed"]:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False))

# 6. STUCK SENSOR
print("\n========== CONSECUTIVE SENSOR VALUES ==========")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

sensor_cols = [
    "loom_age_yr",
    "thread_count",
    "power_cuts_min",
    "weaver_exp_yr",
    "humidity_pct",
    "shift_hours"
]

for col in sensor_cols:
    groups = df[col].ne(df[col].shift()).cumsum()

    runs = (
        df.groupby(groups)
        .agg(
            value=(col, "first"),
            count=(col, "size"),
            start_date=("date", "min"),
            end_date=("date", "max")
        )
    )

    print(f"\n{col}:")
    print(runs.sort_values("count", ascending=False).head(5))

# 7. LEAKING COLUMN
print("\n========== LEAKAGE CHECK ==========")

holdout = pd.read_csv("data/holdout_features.csv")

print("Training columns:")
print(df.columns.tolist())

print("\nHoldout columns:")
print(holdout.columns.tolist())

print("\nCorrelation with target:")
print(df.select_dtypes(include="number").corr()["metres_per_shift"])
