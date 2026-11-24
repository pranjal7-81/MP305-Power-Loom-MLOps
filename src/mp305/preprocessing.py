
import pandas as pd
from pathlib import Path


def clean_data(df):
    """
    Clean the MP305 Power Loom dataset.
    Original dataframe remains unchanged.
    """

    df = df.copy()

    # 1. Remove duplicate records
    df = df.drop_duplicates(subset="record_id", keep="first")

    # 2. Correct target values typed 10 times too large
    typo_mask = df["metres_per_shift"] > 200
    df["metres_per_shift"] = df["metres_per_shift"].astype(float)
    df.loc[typo_mask, "metres_per_shift"] /= 10

    # 3. Handle stuck sensor readings
    # 195 was continuously reported by the thread-count sensor.
    # Replace this reading with missing values for later imputation.
    df["date"] = pd.to_datetime(df["date"])

    stuck_mask = (
        (df["thread_count"] == 195) &
        (df["date"] >= "2026-02-08") &
        (df["date"] <= "2026-02-27")
    )

    df.loc[stuck_mask, "thread_count"] = float("nan")

    # 4. Remove data leakage
    df = df.drop(columns=["metres_checked_at_folding"], errors="ignore")

    # 5. Remove identifier column from model features
    # Keep record_id separately for final predictions.
    return df


def clean_training_data(input_path, output_path):

    df = pd.read_csv(input_path)

    cleaned_df = clean_data(df)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(output_path, index=False)

    print("Original rows:", len(df))
    print("Cleaned rows:", len(cleaned_df))
    print("Duplicates removed:", len(df) - len(cleaned_df))
    print("Remaining missing values:")
    print(cleaned_df.isnull().sum())

    return cleaned_df


if __name__ == "__main__":

    clean_training_data(
        "data/train.csv",
        "data/processed/train_clean.csv"
    )
