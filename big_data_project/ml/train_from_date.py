import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, desc
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

try:
    import subprocess
    java_home = subprocess.check_output(
        ["/usr/libexec/java_home", "-v", "17"], text=True
    ).strip()
    os.environ["JAVA_HOME"] = java_home
except Exception:
    pass

def train_rf_from_date(start_date="2014-01-01"):
    spark = SparkSession.builder.appName("OilPriceRF_FixedDate").getOrCreate()
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    dataset_path = os.path.join(data_dir, "ml_dataset.parquet")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError("Dataset not found. Run preprocess.py first.")

    print(f"Loading dataset and filtering for date >= {start_date}...")
    df = spark.read.parquet(dataset_path)
    df = df.filter(col("date") >= start_date)

    row_count = df.count()
    if row_count == 0:
        print(f"No data found from {start_date}. Check your dataset.")
        return

    print(f"Training on {row_count} total samples from {start_date} onwards.")

    # Chronological Split (80/20)
    df_sorted = df.orderBy("date")
    split_idx = int(row_count * 0.8)
    split_date_row = df_sorted.limit(split_idx).orderBy(desc("date")).limit(1).collect()
    
    if not split_date_row:
        print("Dataset too small to split.")
        return
    
    split_date = split_date_row[0]["date"]
    train_df = df.filter(col("date") <= split_date)
    test_df = df.filter(col("date") > split_date)

    print(f"Split date: {split_date}. Training: {train_df.count()}, Testing: {test_df.count()}")

    feature_cols = [
        "oil_return_1d", "oil_return_3d", "oil_return_7d", "oil_return_14d",
        "event_count", "avg_tone", "avg_goldstein",
        "event_count_3d", "avg_tone_3d", "avg_goldstein_3d",
        "event_count_7d", "avg_tone_7d", "avg_goldstein_7d",
        "event_count_14d", "avg_tone_14d", "avg_goldstein_14d"
    ]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    # RF doesn't strictly need scaling, but keep pipeline consistent
    rf = RandomForestClassifier(
        labelCol="target", featuresCol="features", numTrees=50, maxDepth=5, seed=42
    )

    pipeline = Pipeline(stages=[assembler, rf])
    model = pipeline.fit(train_df)

    # Evaluate
    predictions = model.transform(test_df)
    evaluator = MulticlassClassificationEvaluator(labelCol="target", metricName="accuracy")
    accuracy = evaluator.evaluate(predictions)

    print(f"\n--- Random Forest (from {start_date}) Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")

    # Save Model
    model_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "rf_model_2014")
    model.write().overwrite().save(model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_rf_from_date("2014-01-01")
