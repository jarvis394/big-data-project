import os
import yfinance as yf
import pandas as pd
from google.cloud import bigquery
from datetime import datetime

# Adjust path to find the service account relative to this script's location (one folder up)
SERVICE_ACCOUNT_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "service-account.json")
)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_PATH
PROJECT_ID = "gen-lang-client-0105589972"


def fetch_oil_prices(start_date="2022-01-01", end_date=None):
    print(f"Fetching Crude Oil prices (Brent) from {start_date} to present...")
    # BZ=F is Brent Crude Oil Last Day Financ
    # CL=F is Crude Oil WTI
    # Use CL=F (WTI) as it has robust daily data
    ticker = "CL=F"
    oil_data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)

    # We only need 'Close' price for basic directional daily
    df = pd.DataFrame(oil_data["Close"])
    df.columns = ["oil_price"]
    df.index = pd.to_datetime(df.index).normalize()

    print(f"Fetched {len(df)} days of oil price data.")
    return df


def fetch_gdelt_data(start_date="2022-01-01"):
    print(f"Querying GDELT BigQuery for events from {start_date} to present...")
    client = bigquery.Client(project=PROJECT_ID)

    # Format the start date for GDELT SQLDATE (YYYYMMDD)
    start_sqldate = int(start_date.replace("-", ""))

    # Query: aggregate events daily.
    # We filter by themes relevant to economics/oil if using GKG,
    # but using Events is easier to aggregate by Goldstein and Tone for macro trends.
    # Let's filter events involving "OPEC" or "OIL" or EventRootCode = "04" (Consult) / "19" (Fight) etc.
    # To keep costs low and data relevant, we rely on a global daily aggregate of AvgTone and GoldsteinScale.
    # We'll use the 'events' table and aggregate by SQLDATE, filtering for start_date.

    sql = f"""
    SELECT
      SQLDATE as date_int,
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
    ORDER BY
      SQLDATE DESC
    """

    print(
        "Executing Query... (this might take a few moments and involves BigQuery billing)"
    )
    query_job = client.query(sql)
    results = query_job.result()

    data = []
    for row in results:
        data.append(dict(row))

    df = pd.DataFrame(data)
    if not df.empty:
        # Convert date_int (YYYYMMDD) back to proper datetime
        df["SQLDATE"] = pd.to_datetime(df["date_int"].astype(str), format="%Y%m%d")
        df.set_index("SQLDATE", inplace=True)
        df.drop(columns=["date_int"], inplace=True)
        df.sort_index(inplace=True)

    print(f"Fetched {len(df)} days of GDELT data.")
    return df


def save_data():
    os.makedirs(os.path.join(os.path.dirname(__file__), "data"), exist_ok=True)

    oil_df = fetch_oil_prices(start_date="2022-01-01")
    gdelt_df = fetch_gdelt_data(start_date="2022-01-01")

    oil_path = os.path.join(os.path.dirname(__file__), "data", "oil_prices.csv")
    gdelt_path = os.path.join(os.path.dirname(__file__), "data", "gdelt_events.csv")

    oil_df.to_csv(oil_path)
    gdelt_df.to_csv(gdelt_path)
    print(f"Data saved to {oil_path} and {gdelt_path}")


if __name__ == "__main__":
    save_data()
