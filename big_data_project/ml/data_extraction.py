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

# SQL Config for Themes
THEME_SQL_CONDITIONS = {
    "oil": "(Actor1Name LIKE '%OIL%' OR Actor2Name LIKE '%OIL%' OR Actor1Name = 'OPEC' OR Actor2Name = 'OPEC' OR Actor1Type1Code = 'BUS' OR Actor2Type1Code = 'BUS')",
    "russo_ukraine": "(Actor1CountryCode = 'RUS' OR Actor2CountryCode = 'RUS' OR Actor1CountryCode = 'UKR' OR Actor2CountryCode = 'UKR')",
    "america_iran": "((Actor1CountryCode = 'USA' AND Actor2CountryCode = 'IRN') OR (Actor1CountryCode = 'IRN' AND Actor2CountryCode = 'USA'))"
}

def get_spark():
    return SparkSession.builder.appName("OilPriceDataExtraction").getOrCreate()

def fetch_oil_prices(spark, start_date="2022-01-01", end_date=None):
    print(f"Fetching Crude Oil prices (WTI) from {start_date} to {end_date or 'present'}...")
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

def fetch_theme_data(spark, theme_name, sql_condition, start_date="2022-01-01", end_date=None):
    print(f"Querying GDELT theme '{theme_name}' from {start_date} to {end_date or 'present'}...")
    client = bigquery.Client(project=PROJECT_ID)

    start_sqldate = int(start_date.replace("-", ""))
    end_sqldate = int(end_date.replace("-", "")) if end_date else 99999999

    sql = f"""
    SELECT
      CAST(SQLDATE AS STRING) as date_str,
      COUNT(GLOBALEVENTID) as event_count,
      AVG(AvgTone) as avg_tone,
      AVG(GoldsteinScale) as avg_goldstein
    FROM
      `gdelt-bq.gdeltv2.events`
    WHERE
      SQLDATE >= {start_sqldate} AND SQLDATE <= {end_sqldate}
      AND {sql_condition}
    GROUP BY
      SQLDATE
    """

    query_job = client.query(sql)
    results = query_job.result()

    data = [dict(row) for row in results]
    if not data:
        print(f"No GDELT results found for '{theme_name}'.")
        return spark.createDataFrame(
            [], "date date, event_count long, avg_tone double, avg_goldstein double"
        )

    pdf = pd.DataFrame(data)
    df = spark.createDataFrame(pdf)

    # Convert date_str
    df = df.withColumn("date", to_date(col("date_str"), "yyyyMMdd"))
    df = df.drop("date_str")

    print(f"Fetched {df.count()} days of GDELT data for '{theme_name}'.")
    return df

def save_data():
    spark = get_spark()
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)

    # Use None for end_date to fetch to present
    end_date = None

    oil_df = fetch_oil_prices(spark, start_date="2014-01-01", end_date=end_date)
    oil_path = os.path.join(data_dir, "oil_prices.parquet")
    oil_df.write.mode("overwrite").parquet(oil_path)

    for theme_name, sql_condition in THEME_SQL_CONDITIONS.items():
        theme_df = fetch_theme_data(spark, theme_name, sql_condition, start_date="2022-01-01", end_date=end_date)
        theme_path = os.path.join(data_dir, f"gdelt_{theme_name}.parquet")
        theme_df.write.mode("overwrite").parquet(theme_path)

    print("All data extraction completed successfully.")

if __name__ == "__main__":
    save_data()
