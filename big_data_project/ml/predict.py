import os
import joblib
import pandas as pd
from big_data_project.ml.data_extraction import fetch_oil_prices, fetch_gdelt_data


def predict_tomorrow():
    model_path = os.path.join(
        os.path.dirname(__file__), "models", "rf_classifier.joblib"
    )
    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model not found. Run train.py first.")

    print("Loading trained model...")
    clf = joblib.load(model_path)

    # We need to fetch recent data to compute features
    # Fetching last 7 days is enough to get the 1-day and 3-day returns safely
    print("Fetching recent data...")
    # Get last ~2 weeks
    oil_df = fetch_oil_prices(
        start_date=(pd.Timestamp.now() - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    )
    gdelt_df = fetch_gdelt_data(
        start_date=(pd.Timestamp.now() - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    )

    # Merge and calculate features
    df = oil_df.join(gdelt_df, how="inner")

    df["oil_return_1d"] = df["oil_price"].pct_change(1)
    df["oil_return_3d"] = df["oil_price"].pct_change(3)

    df = df.dropna()

    if df.empty:
        print(
            "Not enough intersected recent data to make a prediction. Is today a trading day/weekend?"
        )
        return

    # Get the latest row
    latest_date = df.index[-1]
    latest_data = df.iloc[-1:]

    features = [
        "oil_price",
        "event_count",
        "avg_tone",
        "avg_goldstein",
        "oil_return_1d",
        "oil_return_3d",
    ]
    X_latest = latest_data[features]

    prediction = clf.predict(X_latest)[0]
    probabilities = clf.predict_proba(X_latest)[0]

    print("\n" + "=" * 40)
    print(f"Prediction for next trading day after {latest_date.strftime('%Y-%m-%d')}:")
    if prediction == 1:
        print("⬆ PRICE EXPECTED TO GO UP")
        print(f"Probability: {probabilities[1] * 100:.2f}%")
    else:
        print("⬇ PRICE EXPECTED TO GO DOWN")
        print(f"Probability: {probabilities[0] * 100:.2f}%")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    predict_tomorrow()
