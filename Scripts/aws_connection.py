import pyathena
import pandas as pd
from pyathena import connect

def get_athena_con():
    conn = connect(
        region_name    = "us-east-1",
        s3_staging_dir = "s3://lending-club-loan-project/athena-results/"
    )
    return conn

def query_athena(sql):
    conn = get_athena_con()
    df   = pd.read_sql(sql, conn)
    return df