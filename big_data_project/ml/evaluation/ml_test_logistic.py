import os
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import col, lag, lead, avg
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

try:
    import subprocess
    java_home = subprocess.check_output(["/usr/libexec/java_home", "-v", "17"], text=True).strip()
    os.environ["JAVA_HOME"] = java_home
except Exception:
    pass

spark = SparkSession.builder.appName("OilPriceLR").getOrCreate()
data_dir = "big_data_project/ml/data"

oil_df = spark.read.parquet(os.path.join(data_dir, "oil_prices.parquet"))
gdelt_df = spark.read.parquet(os.path.join(data_dir, "gdelt_events.parquet"))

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

df = df.withColumn("target_price", lead(col("oil_price"), 1).over(window_spec))
df = df.withColumn("target", (col("target_price") > col("oil_price")).cast("int"))

df = df.dropna()

from pyspark.sql.functions import desc
num_rows = df.count()
split_idx = int(num_rows * 0.8)
split_date = df.orderBy("date").limit(split_idx).orderBy(desc("date")).limit(1).collect()[0]["date"]

train_df = df.filter(col("date") <= split_date)
test_df = df.filter(col("date") > split_date)

feature_cols = [
    "oil_return_1d", "oil_return_3d", "oil_return_7d", "oil_return_14d",
    "event_count", "avg_tone", "avg_goldstein",
    "event_count_3d", "avg_tone_3d", "avg_goldstein_3d",
    "event_count_7d", "avg_tone_7d", "avg_goldstein_7d",
    "event_count_14d", "avg_tone_14d", "avg_goldstein_14d"
]

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_unscaled")
scaler = StandardScaler(inputCol="features_unscaled", outputCol="features", withStd=True, withMean=True)

lr = LogisticRegression(labelCol="target", featuresCol="features", maxIter=100, regParam=0.1, elasticNetParam=0.5)
rf = RandomForestClassifier(labelCol="target", featuresCol="features", numTrees=100, maxDepth=3, seed=42)

pipeline_lr = Pipeline(stages=[assembler, scaler, lr])
pipeline_rf = Pipeline(stages=[assembler, rf])

model_lr = pipeline_lr.fit(train_df)
model_rf = pipeline_rf.fit(train_df)

evaluator = MulticlassClassificationEvaluator(labelCol="target", metricName="accuracy")

print(f"LR Acc: {evaluator.evaluate(model_lr.transform(test_df)):.4f}")
print(f"RF Acc: {evaluator.evaluate(model_rf.transform(test_df)):.4f}")

