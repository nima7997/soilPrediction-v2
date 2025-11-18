import torch
import joblib
import numpy as np
from tiny_nn_phi import TinyPhiNet, FEATURES

scaler = joblib.load("phi_scaler.pkl")

model = TinyPhiNet()
model.load_state_dict(torch.load("phi_tiny_nn.pt"))
model.eval()

# sample row
x = np.array([[qc, fs, u2, EffStress, Fr, Qt, Depth, S_prop]], dtype=np.float32)
x_s = scaler.transform(x)
x_t = torch.tensor(x_s)

with torch.no_grad():
    phi_pred = model(x_t).item()

print("Predicted phi:", phi_pred)
