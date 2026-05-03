import os
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import col, lag, lead, avg

try:
    import subprocess
    java_home = subprocess.check_output(
        ["/usr/libexec/java_home", "-v", "17"], text=True
    ).strip()
    os.environ["JAVA_HOME"] = java_home
except Exception:
    pass

# Swappable configurations
ACTIVE_THEMES = ["oil", "america_iran"]

def prepare_dataset():
    spark = SparkSession.builder.appName("OilPriceRegressionPreprocessing").getOrCreate()
    
    # Read data from the OLD ml directory
    base_dir = os.path.dirname(os.path.dirname(__file__))
    ml_data_dir = os.path.join(base_dir, "ml", "data")

    oil_path = os.path.join(ml_data_dir, "oil_prices.parquet")

    if not os.path.exists(oil_path):
        raise FileNotFoundError(f"Data file not found in {ml_data_dir}. Run ml/data_extraction.py first.")

    print("Loading parquet data...")
    df = spark.read.parquet(oil_path)

    window_spec = Window.orderBy("date")
    window_3d = Window.orderBy("date").rowsBetween(-2, 0)
    window_7d = Window.orderBy("date").rowsBetween(-6, 0)
    window_14d = Window.orderBy("date").rowsBetween(-13, 0)

    # 1. Past oil price returns (1, 3, 7, 14 days)
    for d in [1, 3, 7, 14]:
        df = df.withColumn(f"prev_oil_{d}d", lag(col("oil_price"), d).over(window_spec))
        df = df.withColumn(
            f"oil_return_{d}d", (col("oil_price") - col(f"prev_oil_{d}d")) / col(f"prev_oil_{d}d")
        )

    print(f"Merging features for themes: {ACTIVE_THEMES}...")
    for theme in ACTIVE_THEMES:
        theme_path = os.path.join(ml_data_dir, f"gdelt_{theme}.parquet")
        if not os.path.exists(theme_path):
            print(f"WARNING: Theme parquet not found at {theme_path}. Skipping.")
            continue
            
        theme_df = spark.read.parquet(theme_path)
        
        # Prefix columns to avoid collisions
        for c in ["event_count", "avg_tone", "avg_goldstein"]:
            theme_df = theme_df.withColumnRenamed(c, f"{theme}_{c}")
            
        df = df.join(theme_df, on="date", how="left")
        
        # Fill missing dates with 0 for count and neutral tone
        df = df.fillna({f"{theme}_event_count": 0, f"{theme}_avg_tone": 0.0, f"{theme}_avg_goldstein": 0.0})

        # Generate Rolling Averages for this theme
        for col_name in [f"{theme}_event_count", f"{theme}_avg_tone", f"{theme}_avg_goldstein"]:
            df = df.withColumn(f"{col_name}_3d", avg(col(col_name)).over(window_3d))
            df = df.withColumn(f"{col_name}_7d", avg(col(col_name)).over(window_7d))
            df = df.withColumn(f"{col_name}_14d", avg(col(col_name)).over(window_14d))

    # 3. Shift forward to get target (tomorrow's price)
    df = df.withColumn("target_price", lead(col("oil_price"), 1).over(window_spec))

    # Regression target: True forward percent return
    df = df.withColumn("target", ((col("target_price") - col("oil_price")) / col("oil_price")).cast("double"))

    # Drop intermediate columns and NaNs
    df = df.dropna()
    drop_cols = ["target_price"] + [f"prev_oil_{d}d" for d in [1, 3, 7, 14]]
    df = df.drop(*drop_cols)

    # Save to local data dir in ml_regression
    out_data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(out_data_dir, exist_ok=True)
    dataset_path = os.path.join(out_data_dir, "ml_regression_dataset.parquet")
    
    df.write.mode("overwrite").parquet(dataset_path)

    print(f"Regression dataset prepared and saved to {dataset_path} with {df.count()} rows.")
    return df

if __name__ == "__main__":
    prepare_dataset()
