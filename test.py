# predict_phi.py

import pandas as pd
import joblib

# -----------------------------
# Load model and features
# -----------------------------
model = joblib.load("C_xgb_augmented.joblib")
FEATURES = joblib.load("C_features.joblib")

# -----------------------------
# Load test data
# -----------------------------
test_df = pd.read_csv("NewTest - sheet1.csv")
test_df =test_df.dropna(subset=FEATURES)
# Clean numeric
for c in FEATURES:
    test_df[c] = pd.to_numeric(test_df[c], errors="coerce")

# Drop unusable rows
test_df = test_df.dropna(subset=FEATURES)

# -----------------------------
# Predict phi
# -----------------------------
X_test = test_df[FEATURES]
test_df["C_predicted"] = model.predict(X_test)

print(test_df[["C_predicted"]], )
test_df.to_csv("Predicted_C.csv", index=False)

print("\nSaved predictions to Predicted_phi.csv")
