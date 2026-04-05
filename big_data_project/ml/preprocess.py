import os
import pandas as pd
import numpy as np


def prepare_dataset():
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    oil_path = os.path.join(data_dir, "oil_prices.csv")
    gdelt_path = os.path.join(data_dir, "gdelt_events.csv")

    if not os.path.exists(oil_path) or not os.path.exists(gdelt_path):
        raise FileNotFoundError("Data files not found. Run data_extraction.py first.")

    print("Loading data...")
    oil_df = pd.read_csv(oil_path, index_col=0, parse_dates=True)
    gdelt_df = pd.read_csv(gdelt_path, index_col=0, parse_dates=True)

    # Merge datasets
    # Since oil doesn't trade on weekends/holidays, we will forward-fill oil prices
    # and aggregate weekend GDELT news to the next trading day.
    # A simpler approach for the baseline: inner join on trading dates.
    print("Merging features...")
    df = oil_df.join(gdelt_df, how="inner")

    # Feature Engineering
    # 1. Past oil price returns (1 day, 3 days)
    df["oil_return_1d"] = df["oil_price"].pct_change(1)
    df["oil_return_3d"] = df["oil_price"].pct_change(3)

    # 2. Shift GDELT data so today's news correlates to tomorrow's price (or use yesterday's news to predict today)
    # We want to predict tomorrow's oil price movement using today's news and today's price.
    # Therefore, Target for day T is sign(Price[T+1] - Price[T]).
    # We drop the last row as it won't have a T+1 target.

    df["target_price"] = df["oil_price"].shift(-1)

    # Classification target: 1 if Price goes up, 0 if Price goes down
    df["target"] = (df["target_price"] > df["oil_price"]).astype(int)

    # Drop NaNs that appear due to shift/pct_change
    df = df.dropna()

    # We don't need target_price anymore (to avoid leakage)
    df.drop(columns=["target_price"], inplace=True)

    dataset_path = os.path.join(data_dir, "ml_dataset.csv")
    df.to_csv(dataset_path)
    print(f"Dataset prepared and saved to {dataset_path} with {len(df)} rows.")
    return df


if __name__ == "__main__":
    prepare_dataset()
