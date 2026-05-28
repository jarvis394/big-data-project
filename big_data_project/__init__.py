import os
import sys

# Ensure PySpark workers use the active virtual environment Python
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
