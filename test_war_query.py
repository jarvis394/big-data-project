import os
from google.cloud import bigquery
import pandas as pd

# Paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
SERVICE_ACCOUNT_PATH = os.path.join(BASE_DIR, "service-account.json")
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_PATH
PROJECT_ID = "gen-lang-client-0105589972"

def main():
    print("Querying GDELT...")
    client = bigquery.Client(project=PROJECT_ID)
    sql = """
    SELECT
      CAST(MonthYear AS STRING) as month_year,
      COUNT(GLOBALEVENTID) as event_count,
      AVG(AvgTone) as avg_tone
    FROM
      `gdelt-bq.gdeltv2.events`
    WHERE
      Year >= 2022 AND Year <= 2026
      AND (Actor1CountryCode = 'RUS' OR Actor2CountryCode = 'RUS' 
           OR Actor1CountryCode = 'UKR' OR Actor2CountryCode = 'UKR')
    GROUP BY
      MonthYear
    ORDER BY
      MonthYear
    """
    
    query_job = client.query(sql)
    results = query_job.result()
    
    data = [dict(row) for row in results]
    df = pd.DataFrame(data)
    
    print(df.head())
    
    # Save the data
    df.to_csv("war_sentiment_data.csv", index=False)
    
if __name__ == "__main__":
    main()
