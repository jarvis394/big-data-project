import os
import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import col, lag, desc
from pyspark.ml import PipelineModel
from big_data_project.ml.data_extraction import fetch_oil_prices, fetch_gdelt_data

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
    
    model_path = os.path.join(os.path.dirname(__file__), "models", "spark_rf_model")
    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model not found. Run train.py first.")
        
    print("Loading trained Spark ML model...")
    model = PipelineModel.load(model_path)
    
    # Fetch last 14 days to compute window features
    start_date = (pd.Timestamp.now() - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    print(f"Fetching recent data since {start_date}...")
    
    oil_df = fetch_oil_prices(spark, start_date=start_date)
    gdelt_df = fetch_gdelt_data(spark, start_date=start_date)
    
    # Merge and calculate features (same as preprocess.py)
    df = oil_df.join(gdelt_df, on="date", how="inner")
    
    window_spec = Window.orderBy("date")
    df = df.withColumn("prev_oil_1d", lag(col("oil_price"), 1).over(window_spec))
    df = df.withColumn("prev_oil_3d", lag(col("oil_price"), 3).over(window_spec))
    
    df = df.withColumn("oil_return_1d", (col("oil_price") - col("prev_oil_1d")) / col("prev_oil_1d"))
    df = df.withColumn("oil_return_3d", (col("oil_price") - col("prev_oil_3d")) / col("prev_oil_3d"))
    
    df = df.dropna()
    
    if df.count() == 0:
        print("Not enough intersected recent data to make a prediction.")
        return
        
    # Get the latest row for prediction
    latest_data = df.orderBy(desc("date")).limit(1)
    latest_date = latest_data.collect()[0]['date']
    
    # Make prediction
    predictions = model.transform(latest_data)
    result = predictions.select("prediction", "probability").collect()[0]
    
    prediction = result['prediction']
    probabilities = result['probability'].toArray()
    
    print("\n" + "="*40)
    print(f"Prediction for next trading day after {latest_date}:")
    if prediction == 1.0:
        print("⬆ PRICE EXPECTED TO GO UP")
        print(f"Probability: {probabilities[1]*100:.2f}%")
    else:
        print("⬇ PRICE EXPECTED TO GO DOWN")
        print(f"Probability: {probabilities[0]*100:.2f}%")
    print("="*40 + "\n")

if __name__ == "__main__":
    predict_tomorrow()
