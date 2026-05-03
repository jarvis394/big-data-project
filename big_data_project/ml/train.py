import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, desc
from pyspark.sql.types import DoubleType
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    RandomForestClassifier,
    MultilayerPerceptronClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

from big_data_project.ml.spark_config import get_spark_session


def train_model():
    spark = get_spark_session("OilPriceModelTraining")
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    dataset_path = os.path.join(data_dir, "ml_dataset.parquet")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError("Dataset not found. Run preprocess.py first.")

    print("Loading prepared dataset into Spark...")
    df = spark.read.parquet(dataset_path)

    # Define features and target
    feature_cols = [
        "oil_return_1d",
        "oil_return_3d",
        "oil_return_7d",
        "oil_return_14d",
        "event_count",
        "avg_tone",
        "avg_goldstein",
        "event_count_3d",
        "avg_tone_3d",
        "avg_goldstein_3d",
        "event_count_7d",
        "avg_tone_7d",
        "avg_goldstein_7d",
        "event_count_14d",
        "avg_tone_14d",
        "avg_goldstein_14d",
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

    # 2. Scale features (required for neural networks)
    scaler = StandardScaler(
        inputCol="features", outputCol="scaled_features", withStd=True, withMean=True
    )

    # 3. Tree-based Model (Random Forest)
    rf = RandomForestClassifier(
        labelCol="target",
        featuresCol="features",
        numTrees=50,
        maxDepth=5,
        seed=42,
        predictionCol="rf_prediction",
        probabilityCol="rf_prob",
        rawPredictionCol="rf_raw",
    )

    # 4. Deep Learning Model (Multilayer Perceptron)
    mlp = MultilayerPerceptronClassifier(
        labelCol="target",
        featuresCol="scaled_features",
        layers=[len(feature_cols), 32, 16, 2],
        seed=42,
        blockSize=128,
        maxIter=100,
        predictionCol="mlp_prediction",
        probabilityCol="mlp_prob",
        rawPredictionCol="mlp_raw",
    )

    pipeline = Pipeline(stages=[assembler, scaler, rf, mlp])

    model = pipeline.fit(train_df)

    # Evaluate
    predictions = model.transform(test_df)

    # Soft Voting Ensemble
    @udf(returnType=DoubleType())
    def ensemble_predict(rf_prob, mlp_prob):
        p_1 = (rf_prob[1] + mlp_prob[1]) / 2.0
        p_0 = (rf_prob[0] + mlp_prob[0]) / 2.0
        return 1.0 if p_1 > p_0 else 0.0

    predictions = predictions.withColumn(
        "prediction", ensemble_predict(col("rf_prob"), col("mlp_prob"))
    )

    evaluator = MulticlassClassificationEvaluator(
        labelCol="target", predictionCol="prediction", metricName="accuracy"
    )
    accuracy = evaluator.evaluate(predictions)

    # Evaluate individual models
    rf_accuracy = evaluator.evaluate(
        predictions.withColumn("prediction", col("rf_prediction"))
    )
    mlp_accuracy = evaluator.evaluate(
        predictions.withColumn("prediction", col("mlp_prediction"))
    )

    print("\n--- Model Evaluation ---")
    print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
    print(f"MLP (Deep Learning) Accuracy: {mlp_accuracy:.4f}")
    print(f"Ensemble Accuracy: {accuracy:.4f}")

    # Feature Importance (extracted from the RF model stage)
    rf_model_stage = model.stages[2]
    importances = rf_model_stage.featureImportances

    print("\nRandom Forest Feature Importances:")
    for i, col_name in enumerate(feature_cols):
        print(f"  {col_name}: {importances[i]:.4f}")

    # Save Model
    model_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "spark_ensemble_model")
    model.write().overwrite().save(model_path)
    print(f"\nEnsemble Model saved to {model_path}")


if __name__ == "__main__":
    train_model()
