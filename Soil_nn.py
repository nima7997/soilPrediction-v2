import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# -----------------------------
# Load data
# -----------------------------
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

df = df.dropna(subset=[TARGET] + FEATURES)

X = df[FEATURES].values
y = df[TARGET].values

# -----------------------------
# Train/Holdout split
# -----------------------------
X_train, X_hold, y_train, y_hold = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# -----------------------------
# Bootstrap augmentation + SMALL noise
# -----------------------------
N_BOOT = 300        # fewer is better for small datasets
noise_factor = 0.01 # lower noise to avoid distorting CPT patterns

boot_idx = np.random.choice(len(X_train), size=N_BOOT, replace=True)
X_boot = X_train[boot_idx].copy()
y_boot = y_train[boot_idx].copy()

# feature noise
feature_stds = X_train.std(axis=0)
noise_matrix = np.random.normal(0, noise_factor * feature_stds, size=X_boot.shape)
X_boot += noise_matrix

# target noise (very small)
y_std = y_train.std()
y_boot = y_boot + np.random.normal(0, 0.01 * y_std, size=N_BOOT)

# combine augmented + real
X_train_aug = np.vstack([X_train, X_boot])
y_train_aug = np.concatenate([y_train, y_boot])

print("Training samples:", X_train_aug.shape[0])

# -----------------------------
# Scaling (RobustScaler handles outliers better)
# -----------------------------
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_aug)
X_hold_scaled = scaler.transform(X_hold)

joblib.dump(scaler, "phi_nn_scaler.joblib")

# -----------------------------
# Model architecture (smaller + regularized)
# -----------------------------
model = models.Sequential([
    layers.Dense(32, activation="relu", input_shape=(X_train_scaled.shape[1],)),
    layers.Dropout(0.15),

    layers.Dense(16, activation="relu"),
    layers.Dropout(0.10),

    layers.Dense(8, activation="relu"),
    layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# -----------------------------
# Early stopping
# -----------------------------
early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

# -----------------------------
# Train model
# -----------------------------
history = model.fit(
    X_train_scaled,
    y_train_aug,
    validation_split=0.15,
    epochs=300,
    batch_size=25,
    callbacks=[early_stop],
    verbose=1
)

# -----------------------------
# Evaluate
# -----------------------------
pred = model.predict(X_hold_scaled).flatten()

mae = mean_absolute_error(y_hold, pred)
rmse = mean_squared_error(y_hold, pred)**0.5
r2 = r2_score(y_hold, pred)

print("\n===== φ (NN with Regularization + RobustScaler + Reduced Noise) =====")
print(f"MAE  = {mae:.4f}")
print(f"RMSE = {rmse:.4f}")
print(f"R2   = {r2:.4f}")

# -----------------------------
# Save model
# -----------------------------
model.save("phi_nn_model_fixed.keras")
joblib.dump(FEATURES, "phi_nn_features.joblib")

print("\nModel saved as phi_nn_model_fixed.keras")
