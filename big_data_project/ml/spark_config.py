import os
import subprocess
from pyspark.sql import SparkSession
import sys

def get_spark_session(app_name="SparkApp"):
    """
    Creates or gets a SparkSession with appropriate patches for Java 17+ on macOS.
    """
    # Ensure PYSPARK_PYTHON and PYSPARK_DRIVER_PYTHON use the virtual environment's Python
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    # Ensure JAVA_HOME is set to Java 17
    try:
        java_home = subprocess.check_output(["/usr/libexec/java_home", "-v", "17"], text=True).strip()
        os.environ["JAVA_HOME"] = java_home
    except Exception:
        pass

    # Java 17+ compatibility flags for Spark
    # These prevent the "Connection refused" error by allowing internal API access required by Spark
    java_opts = (
        "--add-opens=java.base/java.lang=ALL-UNNAMED "
        "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED "
        "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED "
        "--add-opens=java.base/java.io=ALL-UNNAMED "
        "--add-opens=java.base/java.net=ALL-UNNAMED "
        "--add-opens=java.base/java.nio=ALL-UNNAMED "
        "--add-opens=java.base/java.util=ALL-UNNAMED "
        "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED "
        "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED "
        "--add-opens=java.base/jdk.internal.ref=ALL-UNNAMED "
        "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED "
        "--add-opens=java.base/sun.nio.cs=ALL-UNNAMED "
        "--add-opens=java.base/sun.security.action=ALL-UNNAMED "
        "--add-opens=java.base/sun.util.calendar=ALL-UNNAMED "
        "--add-opens=java.security.jgss/sun.security.krb5=ALL-UNNAMED "
        "--add-modules=jdk.incubator.vector"
    )
    
    # Apply to submit args for the driver and executor
    os.environ["PYSPARK_SUBMIT_ARGS"] = f'--conf "spark.driver.extraJavaOptions={java_opts}" --conf "spark.executor.extraJavaOptions={java_opts}" pyspark-shell'

    # Safely stop any existing session that might be broken
    try:
        active = SparkSession.getActiveSession()
        if active:
            active.stop()
    except:
        pass
    
    return SparkSession.builder \
        .appName(app_name) \
        .config("spark.driver.host", "127.0.0.1") \
        .config("spark.driver.bindAddress", "127.0.0.1") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .getOrCreate()
