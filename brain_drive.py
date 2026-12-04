# 🧠🏁 PROJECT 1A, Step 3 — The Brain Drives
# No keyboard! The trained brain looks at the road and steers by itself.
# Run it with:  python3 brain_drive.py

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

# --- rebuild the same brain shape as in training ---
model = nn.Sequential(
    nn.Conv2d(3, 24, 5, stride=2), nn.ReLU(),
    nn.Conv2d(24, 36, 5, stride=2), nn.ReLU(),
    nn.Conv2d(36, 48, 3, stride=2), nn.ReLU(),
    nn.Flatten(),
    nn.Linear(48 * 10 * 10, 100), nn.ReLU(),
    nn.Linear(100, 3)
)
model.load_state_dict(torch.load("racecar_brain.pth", map_location="cpu", weights_only=True))
model.eval()   # brain mode: "drive", not "learn"
print("🧠 Brain loaded. It drives now. Close window to stop.")

env = gym.make("CarRacing-v3", render_mode="human")
obs, info = env.reset()

score = 0.0
while True:
    # picture → numbers → brain → action (same feeding as training)
    img = torch.tensor(obs, dtype=torch.float32).permute(2, 0, 1) / 255.0
    with torch.no_grad():
        action = model(img.unsqueeze(0))[0].numpy()

    # the brain only learned steer/gas/brake ranges you used — add a floor of gas
    steer = float(np.clip(action[0], -1.0, 1.0))
    gas = float(np.clip(action[1], 0.3, 1.0))   # never stop completely
    brake = float(np.clip(action[2], 0.0, 0.8))

    obs, reward, terminated, truncated, info = env.step(
        np.array([steer, gas, brake], dtype=np.float32))
    score += reward

    if terminated or truncated:
        print(f"🏁 Episode score: {score:.1f}")
        score = 0.0
        obs, info = env.reset()
