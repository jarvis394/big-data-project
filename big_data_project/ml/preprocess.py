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

    # 2. GDELT rolling averages
    for col_name in ["event_count", "avg_tone", "avg_goldstein"]:
        df = df.withColumn(f"{col_name}_3d", avg(col(col_name)).over(window_3d))
        df = df.withColumn(f"{col_name}_7d", avg(col(col_name)).over(window_7d))
        df = df.withColumn(f"{col_name}_14d", avg(col(col_name)).over(window_14d))

    # 3. Shift forward to get target (tomorrow's price)
    df = df.withColumn("target_price", lead(col("oil_price"), 1).over(window_spec))

    # Classification target: 1 if Price goes up, 0 if Price goes down
    df = df.withColumn("target", (col("target_price") > col("oil_price")).cast("int"))

    # Drop intermediate columns and NaNs
    df = df.dropna()
    drop_cols = ["target_price", "oil_price"] + [f"prev_oil_{d}d" for d in [1, 3, 7, 14]]
    df = df.drop(*drop_cols)

    dataset_path = os.path.join(data_dir, "ml_dataset.parquet")
    df.write.mode("overwrite").parquet(dataset_path)

    print(f"Dataset prepared and saved to {dataset_path} with {df.count()} rows.")
    return df


if __name__ == "__main__":
    prepare_dataset()
