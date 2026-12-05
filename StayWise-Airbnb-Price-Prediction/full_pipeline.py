
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import load_data


# Prepare features automatically
class StayWiseCleaner(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        # Fill missing review information
        X["reviews_per_month"] = X["reviews_per_month"].fillna(0)

        # Create review indicator
        X["has_review"] = (
            X["number_of_reviews"] > 0
        ).astype(int)

        # Remove unnecessary columns
        columns_to_drop = [
            "id",
            "name",
            "host_id",
            "host_name",
            "last_review"
        ]

        X = X.drop(columns=columns_to_drop, errors="ignore")

        return X


# Define feature columns
categorical_features = [
    "neighbourhood_group",
    "neighbourhood",
    "room_type"
]

numerical_features = [
    "latitude",
    "longitude",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
    "has_review"
]


# Build numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Build categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine preprocessing steps
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# Build the COMPLETE pipeline
pipeline = Pipeline([
    ("cleaner", StayWiseCleaner()),
    ("preprocessor", preprocessor),
    ("regressor", GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ))
])


# Load the original data
df = load_data()

# Remove invalid prices
df = df[df["price"] > 0].copy()

X = df.drop(columns=["price"])
y = df["price"]


# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("StayWise Price Prediction")


# Train and evaluate the complete pipeline
with mlflow.start_run(run_name="Complete StayWise Pipeline"):

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    mlflow.log_param("model", "Gradient Boosting")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("learning_rate", 0.05)
    mlflow.log_param("max_depth", 3)

    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2", r2)

    # Save and register the complete pipeline
    mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="staywise-full-pipeline",
        registered_model_name="StayWise-Price-Predictor",
        serialization_format="cloudpickle"
    )

    print("\n--- COMPLETE PIPELINE RESULTS ---")
    print(f"MAE: ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"R2: {r2:.4f}")

    print("\nComplete pipeline registered successfully!")
