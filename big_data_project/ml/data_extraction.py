import os
import yfinance as yf
import pandas as pd
from google.cloud import bigquery
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_date

try:
    import subprocess
    java_home = subprocess.check_output(
        ["/usr/libexec/java_home", "-v", "17"], text=True
    ).strip()
    os.environ["JAVA_HOME"] = java_home
except Exception:
    pass

# Paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SERVICE_ACCOUNT_PATH = os.path.join(BASE_DIR, "service-account.json")
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_PATH
PROJECT_ID = "gen-lang-client-0105589972"

def get_spark():
    return SparkSession.builder \
        .appName("OilPriceDataExtraction") \
        .getOrCreate()

def fetch_oil_prices(spark, start_date="2022-01-01", end_date=None):
    print(f"Fetching Crude Oil prices (WTI) from {start_date} to present...")
    ticker = "CL=F"
    oil_data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)
    
    # Convert pandas to Spark DataFrame
    pdf = pd.DataFrame(oil_data["Close"])
    # Handle the multi-index column if yfinance returns it
    if isinstance(pdf.columns, pd.MultiIndex):
        pdf = pdf.droplevel(1, axis=1)
    
    pdf.columns = ["oil_price"]
    pdf.reset_index(inplace=True)
    pdf.rename(columns={"Date": "date"}, inplace=True)
    
    spark_df = spark.createDataFrame(pdf)
    spark_df = spark_df.withColumn("date", to_date(col("date")))
    
    print(f"Fetched {spark_df.count()} days of oil price data.")
    return spark_df

def fetch_gdelt_data(spark, start_date="2022-01-01"):
    print(f"Querying GDELT BigQuery for events from {start_date} to present using Python client...")
    client = bigquery.Client(project=PROJECT_ID)
    
    start_sqldate = int(start_date.replace("-", ""))
    
    sql = f"""
    SELECT
      CAST(SQLDATE AS STRING) as date_str,
      COUNT(GLOBALEVENTID) as event_count,
      AVG(AvgTone) as avg_tone,
      AVG(GoldsteinScale) as avg_goldstein
    FROM
      `gdelt-bq.gdeltv2.events`
    WHERE
      SQLDATE >= {start_sqldate}
      AND (Actor1Name LIKE '%OIL%' OR Actor2Name LIKE '%OIL%' OR Actor1Name = 'OPEC' OR Actor2Name = 'OPEC' OR Actor1Type1Code = 'BUS' OR Actor2Type1Code = 'BUS')
    GROUP BY
      SQLDATE
    """
    
    query_job = client.query(sql)
    results = query_job.result()
    
    data = [dict(row) for row in results]
    if not data:
        print("No GDELT results found.")
        return spark.createDataFrame([], "date date, event_count long, avg_tone double, avg_goldstein double")
    
    # Convert results to Spark DataFrame
    pdf = pd.DataFrame(data)
    df = spark.createDataFrame(pdf)
    
    # Convert date_str (YYYYMMDD) to DateType
    df = df.withColumn("date", to_date(col("date_str"), "yyyyMMdd"))
    df = df.drop("date_str")
    
    print(f"Fetched {df.count()} days of GDELT data.")
    return df

def save_data():
    spark = get_spark()
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    oil_df = fetch_oil_prices(spark, start_date="2022-01-01")
    gdelt_df = fetch_gdelt_data(spark, start_date="2022-01-01")
    
    # Save as Parquet for Spark-native performance
    oil_path = os.path.join(data_dir, "oil_prices.parquet")
    gdelt_path = os.path.join(data_dir, "gdelt_events.parquet")
    
    oil_df.write.mode("overwrite").parquet(oil_path)
    gdelt_df.write.mode("overwrite").parquet(gdelt_path)
    
    print(f"Data saved to {oil_path} and {gdelt_path}")

if __name__ == "__main__":
    save_data()
