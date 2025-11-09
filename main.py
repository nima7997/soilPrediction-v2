import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv("NewDF - Sheet1.csv")

TARGET = "phi"
FEATURES = [
    "qc",
    "fs",
    "u2",
    "Fr",
    "Effective Stress",
    "Qt",
    "Depth"
]

# Remove rows missing target or features
df = df.dropna(subset=[TARGET] + FEATURES)

X = df[FEATURES]
y = df[TARGET]

# -----------------------------
# Train/Holdout split
# -----------------------------
X_train, X_hold, y_train, y_hold = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# -----------------------------
# Train a SIMPLE Random Forest
# (works shockingly well for small data)
# -----------------------------
model = RandomForestRegressor(
    n_estimators=1000,
    max_depth=20,
    min_samples_leaf=1,
    random_state=500,

)

model.fit(X_train, y_train)

# -----------------------------
# Evaluate on holdout (REAL only)
# -----------------------------
pred = model.predict(X_hold)
print(model.score(X_hold, y_hold))
mae = mean_absolute_error(y_hold, pred)
rmse = mean_squared_error(y_hold, pred)
r2 = r2_score(y_hold, pred)

print("\n===== φ (phi) Holdout Performance =====")
print(f"MAE  = {mae:.4f}")
print(f"RMSE = {rmse:.4f}")
print(f"R2   = {r2:.4f}")

# -----------------------------
# Save the model + feature list
# -----------------------------
joblib.dump(model, "phi_model.joblib")
joblib.dump(FEATURES, "phi_features.joblib")

print("\nModel saved as phi_model.joblib")
