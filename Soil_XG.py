import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("NewDF - Sheet1.csv")

TARGET = "phi"
FEATURES = ["qc", "fs", "u2", "Fr", "Effective Stress", "Qt", "Depth"]

# Drop rows with missing essential values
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
# XGBoost base model config
# -----------------------------
def create_model():
    return XGBRegressor(
        n_estimators=1000,
        max_depth=18,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2,
        reg_alpha=1,
        objective="reg:squarederror",
        random_state=42
    )

# -----------------------------
# Bootstrap ensemble
# -----------------------------
B = 75     # number of bootstrap models
models = []
holdout_preds = []

n = len(X_train)

for i in range(B):
    # sample with replacement
    idx = np.random.choice(n, size=n, replace=True)
    Xb = X_train.iloc[idx]
    yb = y_train.iloc[idx]

    model = create_model()
    model.fit(Xb, yb)
    models.append(model)

    # predict holdout
    pred = model.predict(X_hold)
    holdout_preds.append(pred)

# -----------------------------
# Aggregate predictions
# -----------------------------
holdout_preds = np.array(holdout_preds)
mean_pred = np.mean(holdout_preds, axis=0)
std_pred = np.std(holdout_preds, axis=0)

mae = mean_absolute_error(y_hold, mean_pred)
rmse = mean_squared_error(y_hold, mean_pred)
r2 = r2_score(y_hold, mean_pred)

print("\n===== φ (phi) Bootstrapped XGBoost Performance =====")
print(f"MAE  = {mae:.4f}")
print(f"RMSE = {rmse:.4f}")
print(f"R2   = {r2:.4f}")

print("\nPrediction Uncertainty on Holdout (Std across ensemble):")
print(std_pred)

# -----------------------------
# Save models + features
# -----------------------------
joblib.dump(models, "phi_xgb_bootstrap_models.joblib")
joblib.dump(FEATURES, "phi_features.joblib")

print("\nBootstrap ensemble saved as phi_xgb_bootstrap_models.joblib")
