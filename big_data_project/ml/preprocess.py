import os
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import col, lag, lead

try:
    import subprocess
    java_home = subprocess.check_output(
        ["/usr/libexec/java_home", "-v", "17"], text=True
    ).strip()
    os.environ["JAVA_HOME"] = java_home
except Exception:
    pass

def prepare_dataset():
    spark = SparkSession.builder.appName("OilPricePreprocessing").getOrCreate()
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    
    oil_path = os.path.join(data_dir, "oil_prices.parquet")
    gdelt_path = os.path.join(data_dir, "gdelt_events.parquet")
    
    if not os.path.exists(oil_path) or not os.path.exists(gdelt_path):
        raise FileNotFoundError("Data files not found. Run data_extraction.py first.")
        
    print("Loading parquet data...")
    oil_df = spark.read.parquet(oil_path)
    gdelt_df = spark.read.parquet(gdelt_path)
    
    # Merge datasets
    print("Merging features using Spark join...")
    df = oil_df.join(gdelt_df, on="date", how="inner")
    
    # Feature Engineering using Windows
    # Order by date is crucial for time-series features
    window_spec = Window.orderBy("date")
    
    # 1. Past oil price returns (1 day, 3 days)
    # lag(col, 1) gives us the price from 1 record ago
    df = df.withColumn("prev_oil_1d", lag(col("oil_price"), 1).over(window_spec))
    df = df.withColumn("prev_oil_3d", lag(col("oil_price"), 3).over(window_spec))
    
    # Calculation: (price - prev_price) / prev_price
    df = df.withColumn("oil_return_1d", (col("oil_price") - col("prev_oil_1d")) / col("prev_oil_1d"))
    df = df.withColumn("oil_return_3d", (col("oil_price") - col("prev_oil_3d")) / col("prev_oil_3d"))
    
    # 2. Shift forward to get target (tomorrow's price)
    # lead(col, 1) gives us the price from 1 record ahead
    df = df.withColumn("target_price", lead(col("oil_price"), 1).over(window_spec))
    
    # Classification target: 1 if Price goes up, 0 if Price goes down
    df = df.withColumn("target", (col("target_price") > col("oil_price")).cast("int"))
    
    # Drop intermediate columns and NaNs
    df = df.dropna()
    df = df.drop("prev_oil_1d", "prev_oil_3d", "target_price")
    
    dataset_path = os.path.join(data_dir, "ml_dataset.parquet")
    df.write.mode("overwrite").parquet(dataset_path)
    
    print(f"Dataset prepared and saved to {dataset_path} with {df.count()} rows.")
    return df

if __name__ == "__main__":
    prepare_dataset()
