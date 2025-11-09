# predict_phi.py

import pandas as pd
import joblib

# -----------------------------
# Load model and features
# -----------------------------
model = joblib.load("phi_model.joblib")
FEATURES = joblib.load("phi_features.joblib")

# -----------------------------
# Load test data
# -----------------------------
test_df = pd.read_csv("Test-Data2.csv")

# Clean numeric
for c in FEATURES:
    test_df[c] = pd.to_numeric(test_df[c], errors="coerce")

# Drop unusable rows
test_df = test_df.dropna(subset=FEATURES)

# -----------------------------
# Predict phi
# -----------------------------
X_test = test_df[FEATURES]
test_df["phi_predicted"] = model.predict(X_test)

print(test_df[["phi_predicted"]])
test_df.to_csv("Predicted_phi.csv", index=False)

print("\nSaved predictions to Predicted_phi.csv")
