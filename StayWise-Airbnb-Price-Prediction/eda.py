
import boto3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

# Connect to AWS S3
s3 = boto3.client("s3", region_name="us-east-2")

response = s3.get_object(
    Bucket="staywise-airbnb-data-2026",
    Key="airbnb/raw_data/AB_NYC_2019_data.csv"
)

df = pd.read_csv(BytesIO(response["Body"].read()))

# Dataset information
print("\n--- DATASET INFORMATION ---")
print(df.info())

# Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Duplicate records
print("\n--- DUPLICATES ---")
print("Duplicates:", df.duplicated().sum())

# Price statistics
print("\n--- PRICE STATISTICS ---")
print(df["price"].describe())

# Price distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["price"], bins=50)
plt.title("Airbnb Nightly Price Distribution")
plt.xlabel("Price (USD)")
plt.savefig("price_distribution.png")
plt.show()

# Price by room type
plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="room_type", y="price")
plt.ylim(0, 500)
plt.title("Price Distribution by Room Type")
plt.savefig("price_by_room_type.png")
plt.show()

print("\nEDA completed!")



# Investigating price outliers

print("\n--- PRICE QUALITY CHECK ---")

print("Zero-price listings:", (df["price"] == 0).sum())

print("Negative-price listings:", (df["price"] < 0).sum())

print("\nPrice percentiles:")
print(df["price"].quantile([
    0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.00
]))

print("\nListings above $500:")
print((df["price"] > 500).sum())

print("\nListings above $1000:")
print((df["price"] > 1000).sum())

print("\nTop 10 most expensive listings:")
print(
    df[["name", "neighbourhood", "room_type", "price"]]
    .sort_values("price", ascending=False)
    .head(10)
)



# Investigate unusually high prices

print("\n--- EXTREME PRICE INVESTIGATION ---")

# How many listings have these exact prices?
print("\nFrequency of extreme prices:")
print(
    df["price"].value_counts().head(15)
)

# Listings priced at exactly $10,000
print("\nListings priced at $10,000:")
print(
    df[df["price"] == 10000][
        ["name", "neighbourhood", "room_type", "price"]
    ]
)

# Listings above $5,000
print("\nListings above $5,000:")
print((df["price"] > 5000).sum())

# Calculate the 99th percentile
print("\n99th percentile:")
print(df["price"].quantile(0.99))



# Calculate IQR outlier boundaries

Q1 = df["price"].quantile(0.25)
Q3 = df["price"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print("\n--- IQR OUTLIER ANALYSIS ---")

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

print("Lower boundary:", lower_bound)
print("Upper boundary:", upper_bound)

# Count potential outliers
outliers = df[
    (df["price"] < lower_bound) |
    (df["price"] > upper_bound)
]

print("Potential outliers:", len(outliers))
print("Percentage:", round(len(outliers) / len(df) * 100, 2), "%")



# Examine high-priced listings by room type

high_price = df[df["price"] > 334]

print("\n--- HIGH-PRICE LISTINGS BY ROOM TYPE ---")

print(
    high_price.groupby("room_type")["price"]
    .agg(["count", "median", "mean", "max"])
)

print("\n--- ZERO AND NEGATIVE PRICES ---")

print("Zero prices:", (df["price"] == 0).sum())
print("Negative prices:", (df["price"] < 0).sum())

print("\n--- PRICE DISTRIBUTION AFTER $334 ---")

print(high_price["price"].describe())



# Final data quality checks

print("\n--- MISSING VALUES ---")

missing = df.isnull().sum()

print(missing[missing > 0])

print("\n--- MISSING VALUE PERCENTAGES ---")

missing_percentage = (df.isnull().mean() * 100)

print(missing_percentage[missing_percentage > 0].round(2))

print("\n--- DUPLICATE RECORDS ---")

print("Exact duplicate rows:", df.duplicated().sum())

print("\n--- DATASET SUMMARY ---")

print("Total rows:", len(df))
print("Total columns:", len(df.columns))



# Investigate missing review information

print("\n--- REVIEW DATA INVESTIGATION ---")

# Listings with no reviews
no_reviews = df[df["number_of_reviews"] == 0]

print("Listings with zero reviews:", len(no_reviews))

print(
    "Missing last_review among zero-review listings:",
    no_reviews["last_review"].isnull().sum()
)

print(
    "Missing reviews_per_month among zero-review listings:",
    no_reviews["reviews_per_month"].isnull().sum()
)

# Listings with at least one review
reviewed = df[df["number_of_reviews"] > 0]

print("\nListings with reviews:", len(reviewed))

print(
    "Missing reviews_per_month among reviewed listings:",
    reviewed["reviews_per_month"].isnull().sum()
)
