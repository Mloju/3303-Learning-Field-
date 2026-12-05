
import boto3
import pandas as pd
from io import BytesIO


def load_data():
    bucket_name = "staywise-airbnb-data-2026"
    file_key = "airbnb/raw_data/AB_NYC_2019_data.csv"

    s3 = boto3.client("s3", region_name="us-east-2")

    response = s3.get_object(
        Bucket=bucket_name,
        Key=file_key
    )

    df = pd.read_csv(BytesIO(response["Body"].read()))

    return df


def clean_data(df):

    # Remove listings with zero or invalid prices
    df = df[df["price"] > 0].copy()

    # Fill missing review information
    df["reviews_per_month"] = (
        df["reviews_per_month"].fillna(0)
    )

    # Create a feature showing whether a listing has reviews
    df["has_review"] = (
        df["number_of_reviews"] > 0
    ).astype(int)

    # Remove unnecessary columns
    columns_to_drop = [
        "id",
        "name",
        "host_id",
        "host_name",
        "last_review"
    ]

    df = df.drop(columns=columns_to_drop)

    return df


if __name__ == "__main__":

    df = load_data()

    print("Original dataset:", df.shape)

    cleaned_df = clean_data(df)

    print("Cleaned dataset:", cleaned_df.shape)

    print("\nRemaining missing values:")
    print(cleaned_df.isnull().sum())

    print("\nFirst five cleaned records:")
    print(cleaned_df.head())

    print("\n--- CATEGORICAL FEATURE SUMMARY ---")
    
    print("Neighbourhood groups:")
    print(cleaned_df["neighbourhood_group"].value_counts())
    print("\nRoom types:")
    print(cleaned_df["room_type"].value_counts())
    print("\nNumber of unique neighbourhoods:")
    print(cleaned_df["neighbourhood"].nunique())