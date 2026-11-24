
import pandas as pd

from src.mp305.preprocessing import clean_data


def sample_data():
    return pd.DataFrame({
        "record_id": ["R1", "R2", "R3", "R4"],
        "date": [
            "2026-01-23",
            "2026-02-10",
            "2026-03-08",
            "2026-03-09"
        ],
        "loom_age_yr": [10, 12, 15, 11],
        "thread_count": [150, 195, 160, 170],
        "power_cuts_min": [5, 10, 3, 4],
        "weaver_exp_yr": [5, 7, 8, 6],
        "humidity_pct": [60, 65, 55, 58],
        "shift_hours": [8, 8, 7, 8],
        "fabric": ["cotton", "silk", "cotton", "polyester"],
        "shed": ["Shed 1", "Shed 3", "Shed 2", "Shed 1"],
        "metres_per_shift": [355, 305, 465, 50],
        "metres_checked_at_folding": [40, 35, 50, 45]
    })


def test_duplicate_records_are_removed():
    df = sample_data()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    cleaned = clean_data(df)

    assert len(cleaned) == 4
    assert cleaned["record_id"].is_unique


def test_target_values_are_corrected():
    df = sample_data()

    cleaned = clean_data(df)

    assert cleaned.loc[cleaned["record_id"] == "R1",
                       "metres_per_shift"].iloc[0] == 35.5

    assert cleaned.loc[cleaned["record_id"] == "R2",
                       "metres_per_shift"].iloc[0] == 30.5


def test_stuck_sensor_values_are_handled():
    df = sample_data()

    cleaned = clean_data(df)

    value = cleaned.loc[
        cleaned["record_id"] == "R2", "thread_count"
    ].iloc[0]

    assert pd.isna(value)


def test_leaking_column_is_removed():
    cleaned = clean_data(sample_data())

    assert "metres_checked_at_folding" not in cleaned.columns
