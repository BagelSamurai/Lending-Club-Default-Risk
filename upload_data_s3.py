import boto3
import urllib3
from boto3.s3.transfer import TransferConfig

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

s3 = boto3.client(
    's3',
    region_name='us-east-1',
    verify=False
)

config = TransferConfig(
    multipart_threshold = 100 * 1024 * 1024,
    multipart_chunksize = 100 * 1024 * 1024,
    max_concurrency     = 3,
    use_threads         = True
)

file_path = r"D:\Projects\Data Science Projects\Loan\Data\accepted_2007_to_2018q4.csv\accepted_2007_to_2018Q4.csv"

def progress(bytes_transferred):
    print(f"Uploaded: {bytes_transferred / 1e6:.1f} MB", end="\r")

print("Starting upload...")
s3.upload_file(
    Filename = file_path,
    Bucket   = "lending-club-loan-project",
    Key      = "raw/accepted_2007_to_2018Q4.csv",
    Config   = config,
    Callback = progress
)
print("\nDone!")