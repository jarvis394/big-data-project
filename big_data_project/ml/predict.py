import os
import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import col, lag, desc, avg
from pyspark.ml import PipelineModel
from big_data_project.ml.data_extraction import fetch_oil_prices, fetch_theme_data, THEME_SQL_CONDITIONS

try:
    import subprocess

    java_home = subprocess.check_output(
        ["/usr/libexec/java_home", "-v", "17"], text=True
    ).strip()
    os.environ["JAVA_HOME"] = java_home
except Exception:
    pass


def predict_tomorrow():
    spark = SparkSession.builder.appName("OilPricePredictionInference").getOrCreate()

    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    SERVICE_ACCOUNT_PATH = os.path.join(BASE_DIR, "service-account.json")
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_PATH

    model_path = os.path.join(os.path.dirname(__file__), "models", "spark_ensemble_model")
    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained ensemble model not found. Run train.py first.")

    print("Loading trained Spark ML ensemble model...")
    model = PipelineModel.load(model_path)

    # Fetch last 30 days to compute window features
    start_date = (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    print(f"Fetching recent data since {start_date}...")

    oil_df = fetch_oil_prices(spark, start_date=start_date)
    gdelt_df = fetch_theme_data(spark, "oil", THEME_SQL_CONDITIONS["oil"], start_date=start_date)

    # Merge and calculate features (same as preprocess.py)
    df = oil_df.join(gdelt_df, on="date", how="inner")

    window_spec = Window.orderBy("date")
    window_3d = Window.orderBy("date").rowsBetween(-2, 0)
    window_7d = Window.orderBy("date").rowsBetween(-6, 0)
    window_14d = Window.orderBy("date").rowsBetween(-13, 0)

    for d in [1, 3, 7, 14]:
        df = df.withColumn(f"prev_oil_{d}d", lag(col("oil_price"), d).over(window_spec))
        df = df.withColumn(f"oil_return_{d}d", (col("oil_price") - col(f"prev_oil_{d}d")) / col(f"prev_oil_{d}d"))

    for col_name in ["event_count", "avg_tone", "avg_goldstein"]:
        df = df.withColumn(f"{col_name}_3d", avg(col(col_name)).over(window_3d))
        df = df.withColumn(f"{col_name}_7d", avg(col(col_name)).over(window_7d))
        df = df.withColumn(f"{col_name}_14d", avg(col(col_name)).over(window_14d))

    df = df.dropna()

    if df.count() == 0:
        print("Not enough intersected recent data to make a prediction.")
        return

    # Get the latest row for prediction
    latest_data = df.orderBy(desc("date")).limit(1)
    latest_date = latest_data.collect()[0]["date"]

    # Make prediction using the ensemble pipeline
    predictions = model.transform(latest_data)
    result = predictions.select("rf_prob", "mlp_prob").collect()[0]

    rf_prob = result["rf_prob"].toArray()
    mlp_prob = result["mlp_prob"].toArray()

    prob_up = (rf_prob[1] + mlp_prob[1]) / 2.0
    prob_down = (rf_prob[0] + mlp_prob[0]) / 2.0
    
    prediction = 1.0 if prob_up > prob_down else 0.0

    print("\n" + "=" * 40)
    print(f"Prediction for next trading day after {latest_date}:")
    if prediction == 1.0:
        print("⬆ PRICE EXPECTED TO GO UP")
        print(f"Probability: {prob_up * 100:.2f}%")
    else:
        print("⬇ PRICE EXPECTED TO GO DOWN")
        print(f"Probability: {prob_down * 100:.2f}%")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    predict_tomorrow()
