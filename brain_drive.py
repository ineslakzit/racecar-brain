# 🧠🏁 PROJECT 1A, Step 3 (v4) — The Brain Drives (steering-only + cruise control)
# The brain steers. Gas is automatic (cruise control). No keyboard needed.
# Run it with:  python3 brain_drive.py

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

# --- same brain shape as v4 training (cropped pictures, 1 output) ---
model = nn.Sequential(
    nn.Conv2d(3, 24, 5, stride=2), nn.ReLU(),
    nn.Conv2d(24, 36, 5, stride=2), nn.ReLU(),
    nn.Conv2d(36, 48, 3, stride=2), nn.ReLU(),
    nn.Flatten(),
    nn.Linear(48 * 8 * 10, 100), nn.ReLU(),
    nn.Linear(100, 1)
)
model.load_state_dict(torch.load("racecar_brain_v4.pth", map_location="cpu", weights_only=True))
model.eval()
print("🧠 Brain v4 loaded — it steers, cruise control does the gas. Close window to stop.")

CRUISE_SPEED = 0.6   # constant gas — like cruise control

env = gym.make("CarRacing-v3", render_mode="human")
obs, info = env.reset()

score = 0.0
while True:
    img = torch.tensor(obs[:84], dtype=torch.float32).permute(2, 0, 1) / 255.0  # crop dashboard
    with torch.no_grad():
        steer = float(np.clip(model(img.unsqueeze(0))[0, 0].numpy(), -1.0, 1.0))

    obs, reward, terminated, truncated, info = env.step(
        np.array([steer, CRUISE_SPEED, 0.0], dtype=np.float32))
    score += reward

    if terminated or truncated:
        print(f"🏁 Episode score: {score:.1f}")
        score = 0.0
        obs, info = env.reset()
