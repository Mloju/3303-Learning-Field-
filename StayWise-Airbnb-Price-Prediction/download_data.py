
import boto3
import pandas as pd
from io import BytesIO

# AWS S3 details
bucket_name = "staywise-airbnb-data-2026"
file_key = "airbnb/raw_data/AB_NYC_2019_data.csv"

# Connect to S3
s3 = boto3.client("s3", region_name="us-east-2")

# Retrieve the CSV file
response = s3.get_object(
    Bucket=bucket_name,
    Key=file_key
)

# Read the dataset into Pandas
df = pd.read_csv(BytesIO(response["Body"].read()))

# Display results
print("Dataset downloaded successfully!")
print("Dataset shape:", df.shape)
print(df.head())
