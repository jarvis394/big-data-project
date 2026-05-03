import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, desc
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

try:
    import subprocess
    java_home = subprocess.check_output(
        ["/usr/libexec/java_home", "-v", "17"], text=True
    ).strip()
    os.environ["JAVA_HOME"] = java_home
except Exception:
    pass

def train_model():
    spark = SparkSession.builder.appName("OilPriceRegressionTrain").getOrCreate()
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    dataset_path = os.path.join(data_dir, "ml_regression_dataset.parquet")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Run preprocess.py first.")

    print(f"Loading dataset from {dataset_path}...")
    df = spark.read.parquet(dataset_path)
    
    # Chronological Split (80/20)
    df_sorted = df.orderBy("date")
    num_rows = df.count()
    split_date_row = df_sorted.limit(int(num_rows * 0.75)).orderBy(desc("date")).limit(1).collect()
    split_date = split_date_row[0]["date"]
    print(f"Splitting data chronologically at {split_date}")

    train_df = df.filter(col("date") <= split_date)
    test_df = df.filter(col("date") > split_date)

    print(f"Training set: {train_df.count()} rows")
    print(f"Testing set: {test_df.count()} rows")

    feature_cols = [c for c in df.columns if c not in ["date", "target", "oil_price"]]
    
    # Assemble and Scale
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=True)

    # 1. Random Forest Regressor
    rf = RandomForestRegressor(featuresCol="features", labelCol="target", predictionCol="rf_prediction", numTrees=100, maxDepth=6, seed=42)
    
    # 2. Gradient Boosted Trees Regressor
    gbt = GBTRegressor(featuresCol="features", labelCol="target", predictionCol="gbt_prediction", maxIter=50, maxDepth=4, seed=42)

    # Build the pipeline
    pipeline = Pipeline(stages=[assembler, scaler, rf, gbt])

    print("Training the ensemble regression pipeline...")
    model = pipeline.fit(train_df)

    print("Evaluating models on the test set...")
    predictions = model.transform(test_df)

    # Combine predictions: (rf_prediction + gbt_prediction) / 2
    predictions = predictions.withColumn("ensemble_prediction", (col("rf_prediction") + col("gbt_prediction")) / 2.0)

    # Evaluate RMSE and R2
    rmse_evaluator = RegressionEvaluator(labelCol="target", metricName="rmse")
    r2_evaluator = RegressionEvaluator(labelCol="target", metricName="r2")
    
    for pred_col, model_name in [("rf_prediction", "Random Forest"), ("gbt_prediction", "GBT"), ("ensemble_prediction", "Ensemble")]:
        rmse_val = rmse_evaluator.setPredictionCol(pred_col).evaluate(predictions)
        r2_val = r2_evaluator.setPredictionCol(pred_col).evaluate(predictions)
        print(f"\n[{model_name}]")
        print(f"RMSE: {rmse_val:.6f}")
        print(f"R-Squared: {r2_val:.6f}")

    # Save model
    model_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "spark_regression_ensemble_model")
    
    print(f"\nSaving regression ensemble model to {model_path}...")
    model.write().overwrite().save(model_path)
    print("Model saved successfully.")

if __name__ == "__main__":
    train_model()
