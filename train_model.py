import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("Housing.csv")

X = df[["area", "bedrooms", "bathrooms", "stories", "parking"]]

y = df["price"]

#Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training set shape:", X_train.shape)
print("Test set shape:", X_test.shape)

from sklearn.linear_model import LinearRegression

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

print("Model training complete!")

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Make predictions on test set
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation Results:")
print("MAE:", mae)
print("MSE:", mse)
print("R² Score:", r2)

import joblib

# 9. Save trained model
joblib.dump(model, "house_price_model.pkl")

print("Model saved successfully!")