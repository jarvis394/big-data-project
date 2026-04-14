import os
import pandas as pd
from google.cloud import bigquery

# Paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
SERVICE_ACCOUNT_PATH = os.path.join(BASE_DIR, "service-account.json")
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_PATH
PROJECT_ID = "gen-lang-client-0105589972"

def main():
    print("Querying GDELT Global Knowledge Graph for economic themes (2022-2024)...")
    client = bigquery.Client(project=PROJECT_ID)
    
    # We query the partitioned GKG table to avoid massive full-table scans.
    # Grouping by YYYYMM format string.
    sql = """
    SELECT 
      FORMAT_TIMESTAMP('%Y%m', _PARTITIONTIME) as month_year,
      COUNTIF(REGEXP_CONTAINS(V2Themes, r'(?i)SANCTIONS')) as sanctions_count,
      COUNTIF(REGEXP_CONTAINS(V2Themes, r'(?i)WB_507_ENERGY_AND_EXTRACTIVES')) as energy_count,
      COUNTIF(REGEXP_CONTAINS(V2Themes, r'(?i)WB_698_TRADE')) as trade_count
    FROM 
      `gdelt-bq.gdeltv2.gkg_partitioned`
    WHERE 
      _PARTITIONTIME >= TIMESTAMP('2022-01-01')
      AND _PARTITIONTIME < TIMESTAMP('2025-01-01')
    GROUP BY 
      month_year
    ORDER BY 
      month_year
    """
    
    query_job = client.query(sql)
    results = query_job.result()
    
    data = [dict(row) for row in results]
    df = pd.DataFrame(data)
    
    print("Data sample:")
    print(df.head())
    
    csv_path = "economic_themes_data.csv"
    df.to_csv(csv_path, index=False)
    print(f"Data saved to {csv_path}")

if __name__ == "__main__":
    main()
