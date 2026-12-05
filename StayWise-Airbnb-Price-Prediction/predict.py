
import mlflow
import mlflow.sklearn
import pandas as pd

# Connect to our MLflow database
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Load our registered complete pipeline (Version 2)
model_uri = "models:/StayWise-Price-Predictor/2"

model = mlflow.sklearn.load_model(model_uri)

# Create a fictional Airbnb listing
new_listing = pd.DataFrame([{
    "id": 999999,
    "name": "Beautiful Manhattan Apartment",
    "host_id": 888888,
    "host_name": "Test Host",
    "neighbourhood_group": "Manhattan",
    "neighbourhood": "Midtown",
    "latitude": 40.7549,
    "longitude": -73.9840,
    "room_type": "Entire home/apt",
    "minimum_nights": 2,
    "number_of_reviews": 40,
    "last_review": "2019-06-15",
    "reviews_per_month": 2.5,
    "calculated_host_listings_count": 1,
    "availability_365": 200
}])

# Predict nightly price
predicted_price = model.predict(new_listing)[0]

print("\n--- STAYWISE PRICE PREDICTION ---")
print("Location: Manhattan, New York")
print("Room type: Entire home/apartment")
print(f"Predicted nightly price: ${predicted_price:.2f}")
