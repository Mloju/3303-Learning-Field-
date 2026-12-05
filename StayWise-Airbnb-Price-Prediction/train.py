
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from model_preprocessing import (
    X_train_processed,
    X_test_processed,
    y_train,
    y_test
)

# Create our first model
model = LinearRegression()

# Train the model
model.fit(X_train_processed, y_train)

# Make predictions
predictions = model.predict(X_test_processed)

# Evaluate the model
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\n--- LINEAR REGRESSION RESULTS ---")
print(f"MAE: ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"R2 Score: {r2:.4f}")
