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
# Bootstrap + Noise Augmentation
# -----------------------------
N_BOOT = 700          # bootstrapped sample size
noise_factor = 0.03   # 3 percent noise

# Bootstrap indices
boot_idx = np.random.choice(len(X_train), size=N_BOOT, replace=True)
X_boot = X_train.iloc[boot_idx].copy()
y_boot = y_train.iloc[boot_idx].copy()

# Add Gaussian noise to features
for col in FEATURES:
    std = X_train[col].std()
    noise = np.random.normal(0, noise_factor * std, size=N_BOOT)
    X_boot[col] += noise

# Add Gaussian noise to target phi
y_std = y_train.std()
y_noise = np.random.normal(0, noise_factor * y_std, size=N_BOOT)
y_boot += y_noise

# Combine real + augmented
X_train_aug = pd.concat([X_train, X_boot], ignore_index=True)
y_train_aug = pd.concat([y_train, y_boot], ignore_index=True)

print(f"\nTraining size before: {len(X_train)}")
print(f"Training size after augmentation: {len(X_train_aug)}")

# -----------------------------
# XGBoost Model
# -----------------------------
model = XGBRegressor(
    n_estimators=1000,
    max_depth=20,
    learning_rate=0.03,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=2,
    reg_alpha=1,
    objective="reg:squarederror",
    random_state=42
)

model.fit(X_train_aug, y_train_aug)

# -----------------------------
# Evaluate on Holdout
# -----------------------------
pred = model.predict(X_hold)

mae = mean_absolute_error(y_hold, pred)
rmse = mean_squared_error(y_hold, pred)
r2 = r2_score(y_hold, pred)

print("\n===== φ (phi) Holdout Performance (XGBoost + Augmented Bootstrap) =====")
print(f"MAE  = {mae:.4f}")
print(f"RMSE = {rmse:.4f}")
print(f"R2   = {r2:.4f}")

df["phi_pred"] = model.predict(df[FEATURES])

# Save to Excel
output_file = "NewDF_with_predictions.xlsx"
df.to_excel(output_file, index=False)

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(model, "phi_xgb_augmented2.joblib")
joblib.dump(FEATURES, "phi_features2.joblib")

print("\nModel saved as phi_xgb_augmented.joblib")
