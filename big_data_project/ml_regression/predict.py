import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, desc
from pyspark.ml import PipelineModel

try:
    import subprocess
    java_home = subprocess.check_output(
        ["/usr/libexec/java_home", "-v", "17"], text=True
    ).strip()
    os.environ["JAVA_HOME"] = java_home
except Exception:
    pass

def predict_latest():
    spark = SparkSession.builder.appName("OilPriceRegressionPredict").getOrCreate()

    BASE_DIR = os.path.dirname(os.path.dirname(__file__))
    SERVICE_ACCOUNT_PATH = os.path.join(BASE_DIR, "service-account.json")
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_PATH

    model_path = os.path.join(os.path.dirname(__file__), "models", "spark_regression_ensemble_model")
    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained regression ensemble model not found. Run train.py first.")

    print("Loading trained Spark ML regression ensemble model...")
    model = PipelineModel.load(model_path)

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    dataset_path = os.path.join(data_dir, "ml_regression_dataset.parquet")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError("Regression dataset not found. Run preprocess.py first.")

    print("Reading latest window mapping...")
    df = spark.read.parquet(dataset_path)
    
    # Get the latest day's row for prediction
    latest_data = df.orderBy(desc("date")).limit(1)
    latest_date = latest_data.collect()[0]["date"]

    print("Making prediction using dual-tree regressors...")
    predictions = model.transform(latest_data)
    
    # Collect continuous predictions
    result = predictions.select("rf_prediction", "gbt_prediction").collect()[0]

    rf_pred = float(result["rf_prediction"])
    gbt_pred = float(result["gbt_prediction"])
    ensemble_pred = (rf_pred + gbt_pred) / 2.0

    print("\n" + "=" * 55)
    print(f"FRACTIONAL RETURN PREDICTION (Next day after {latest_date})")
    print("=" * 55)
    print(f"Random Forest Regressor    : {rf_pred * 100:>+7.2f}%")
    print(f"Gradient Boosted Trees     : {gbt_pred * 100:>+7.2f}%")
    print("-" * 55)
    
    if ensemble_pred > 0:
        print(f"📈 ENSEMBLE FORECAST: EXPECT PRICE INCREASE OF {ensemble_pred * 100:.2f}%")
    else:
        print(f"📉 ENSEMBLE FORECAST: EXPECT PRICE DECREASE OF {abs(ensemble_pred) * 100:.2f}%")
    print("=" * 55 + "\n")

if __name__ == "__main__":
    predict_latest()
