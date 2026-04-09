import os
import inquirer
from google.cloud import bigquery
from dotenv import load_dotenv
from google import genai

try:
    import subprocess

    java_home = subprocess.check_output(
        ["/usr/libexec/java_home", "-v", "17"], text=True
    ).strip()
    os.environ["JAVA_HOME"] = java_home
except Exception:
    pass

SERVICE_ACCOUNT_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "service-account.json")
)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_PATH

PROJECT_ID = "gen-lang-client-0105589972"
LOCATION = "us-central1"


def translate_to_sql(question: str, schema_context: str) -> str:
    """Translates a human language question to a BigQuery SQL query for GDELT."""
    print("Initiating Gemini API...")

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")

    client = genai.Client(api_key=api_key)

    prompt = f"""
    You are an expert Google BigQuery data analyst. 
    You are given a question in human language about the GDELT 2.0 database.
    Your task is to translate it into a valid Google Standard SQL query for BigQuery.
    
    The database dataset is `gdelt-bq.gdeltv2`.
    
    Here are the available tables and their columns:
    {schema_context}
    
    Requirements:
    - Respond ONLY with the valid SQL query, nothing else.
    - Do not include markdown formatted code blocks (no ```sql or ```).
    - Ensure field names and logic match the schema strictly.
    - When selecting columns, select only the columns that are meaningful for the question (max 10 columns). Include other columns at user's request.
    - Be careful with timestamps. They are INTEGERS, not standard dates!
      - `SQLDATE` is formatted as `YYYYMMDD` (e.g., 20250405).
      - `MonthYear` is formatted as `YYYYMM` (e.g., 202504).
      - `DATEADDED` (in events) is formatted as `YYYYMMDDHHMMSS`.
      - `DATE` (in gkg) is formatted as `YYYYMMDDHHMMSS`.
    - Do NOT use functions like `TIMESTAMP_SECONDS()` on these columns. Compare them directly using CAST to INT64 or STRING.
    
    Question: {question}
    SQL Query:
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite", contents=prompt
    )

    # Clean up markdown formatting if any
    sql = response.text.strip()
    if sql.startswith("```sql"):
        sql = sql[6:]
    if sql.startswith("```"):
        sql = sql[3:]
    if sql.endswith("```"):
        sql = sql[:-3]

    return sql.strip()


def run_query(sql: str):
    """Executes the BigQuery SQL using the python client."""
    client = bigquery.Client(project=PROJECT_ID)

    print("-" * 50)
    print(f"Generated SQL Query:\n{sql}")
    print("-" * 50)
    print("Executing query against BigQuery...")

    try:
        query_job = client.query(sql)
        results = query_job.result()

        if results.total_rows == 0:
            print("No results found.")
            return

        data = []
        for i, row in enumerate(results):
            data.append(dict(row))
            # Safely limit in case the query returns too many rows
            if i >= 99:
                break

        if data:
            from pyspark.sql import SparkSession
            from pyspark.sql.types import (
                StructType,
                StructField,
                StringType,
                LongType,
                DoubleType,
                BooleanType,
                TimestampType,
                DateType,
            )
            import logging

            # Reduce verbose py4j logging
            logging.getLogger("py4j").setLevel(logging.ERROR)

            spark = SparkSession.builder.appName("GDELT-project").getOrCreate()
            spark.sparkContext.setLogLevel("ERROR")

            # Map BigQuery schema to PySpark schema to avoid inference errors with nulls
            spark_fields = []
            for field in results.schema:
                ftype = field.field_type.upper()
                if ftype in ["INTEGER", "INT64"]:
                    spark_type = LongType()
                elif ftype in ["FLOAT", "FLOAT64", "NUMERIC", "BIGNUMERIC"]:
                    spark_type = DoubleType()
                elif ftype in ["BOOLEAN", "BOOL"]:
                    spark_type = BooleanType()
                elif ftype in ["TIMESTAMP"]:
                    spark_type = TimestampType()
                elif ftype in ["DATE"]:
                    spark_type = DateType()
                else:
                    spark_type = StringType()

                spark_fields.append(StructField(field.name, spark_type, True))

            schema = StructType(spark_fields)

            df = spark.createDataFrame(data, schema=schema)
            df.show(100, truncate=False)

    except Exception as e:
        print(f"Error executing query: {e}")


def main():
    print("Fetching database schemas...")
    try:
        bq_client = bigquery.Client(project=PROJECT_ID)
        schema_context = ""
        for table_name in ["events", "gkg"]:
            table = bq_client.get_table(f"gdelt-bq.gdeltv2.{table_name}")
            schema_context += f"Table `gdelt-bq.gdeltv2.{table_name}` schema:\n"
            columns = [f"{field.name} ({field.field_type})" for field in table.schema]
            schema_context += ", ".join(columns) + "\n\n"
    except Exception as e:
        print(f"Warning: Could not fetch schema info: {e}")
        schema_context = (
            "Important tables include `events` and `gkg` (Global Knowledge Graph)."
        )

    print("Type 'exit' or 'quit' to quit.\n")

    last_question = ""
    while True:
        try:
            questions = [
                inquirer.Editor(
                    "question",
                    message="Describe the data you want to query (type 'exit' to quit)",
                    default=last_question,
                )
            ]
            answers = inquirer.prompt(questions)

            if not answers or answers["question"] is None:
                print("Exiting...")
                break

            question = answers["question"].strip()

            if question.lower() in ["exit", "quit"]:
                print("Exiting...")
                break

            if not question:
                continue

            last_question = question

            sql_query = translate_to_sql(question, schema_context)

            if not sql_query:
                print(
                    "Gemini returned an empty query. Please try phrasing your question differently."
                )
                continue

            run_query(sql_query)
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nCaught an error: {e}")


if __name__ == "__main__":
    main()
