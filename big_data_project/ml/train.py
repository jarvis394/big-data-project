import os
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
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


def train_model():
    spark = SparkSession.builder.appName("OilPriceModelTraining").getOrCreate()
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    dataset_path = os.path.join(data_dir, "ml_dataset.parquet")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError("Dataset not found. Run preprocess.py first.")

    print("Loading prepared dataset into Spark...")
    df = spark.read.parquet(dataset_path)

    # Define features and target
    feature_cols = [
        "oil_return_1d", "oil_return_3d", "oil_return_7d", "oil_return_14d",
        "event_count", "avg_tone", "avg_goldstein",
        "event_count_3d", "avg_tone_3d", "avg_goldstein_3d",
        "event_count_7d", "avg_tone_7d", "avg_goldstein_7d",
        "event_count_14d", "avg_tone_14d", "avg_goldstein_14d"
    ]

    # Chronological Split
    # Spark doesn't guarantee order, so we count and take the first 80% by date
    num_rows = df.count()
    split_idx = int(num_rows * 0.8)

    # Sort and add index to precisely split (or just filter by date if we knew the date)
    df_sorted = df.orderBy("date")
    # A simple but effective way is to take the date at 80% mark
    split_date_row = df_sorted.limit(split_idx).orderBy(desc("date")).limit(1).collect()
    if not split_date_row:
        print("Dataset too small to split.")
        return

    split_date = split_date_row[0]["date"]

    train_df = df.filter(col("date") <= split_date)
    test_df = df.filter(col("date") > split_date)

    print(
        f"Training on {train_df.count()} samples, testing on {test_df.count()} samples."
    )

    # ML Pipeline
    # 1. Assemble features into a vector
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

    # 2. Random Forest Classifier
    rf = RandomForestClassifier(
        labelCol="target", featuresCol="features", numTrees=50, maxDepth=3, seed=42
    )

    pipeline = Pipeline(stages=[assembler, rf])

    model = pipeline.fit(train_df)

    # Evaluate
    predictions = model.transform(test_df)

    evaluator = MulticlassClassificationEvaluator(
        labelCol="target", predictionCol="prediction", metricName="accuracy"
    )
    accuracy = evaluator.evaluate(predictions)

    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")

    # Feature Importance (extracted from the RF model stage)
    rf_model = model.stages[1]
    importances = rf_model.featureImportances

    print("\nFeature Importances:")
    for i, col_name in enumerate(feature_cols):
        print(f"  {col_name}: {importances[i]:.4f}")

    # Save Model
    model_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "spark_rf_model")
    model.write().overwrite().save(model_path)
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    from pyspark.sql.functions import col, desc  # Import for this script's scope

    train_model()
