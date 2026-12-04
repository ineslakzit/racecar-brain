# 📦 PROJECT 1A, Step 2 — The Flight Recorder
# Drive like before. This version secretly saves every picture + every key press.
# Arrow keys: LEFT/RIGHT steer, UP gas, DOWN brake. Close window to stop.
# Run it with:  python3 record_racecar.py

import gymnasium as gym
import pygame
import numpy as np
import os
import csv

# --- create the storage boxes ---
os.makedirs("data/frames", exist_ok=True)          # folder for the pictures
csv_file = open("data/inputs.csv", "a", newline="") # spreadsheet for your inputs
writer = csv.writer(csv_file)

# --- continue counting from where old recordings stopped ---
existing = len(os.listdir("data/frames"))
frame_number = existing
print(f"📦 Recorder on. {existing} frames already saved. Drive! Close window to stop.")

env = gym.make("CarRacing-v3", render_mode="human")
obs, info = env.reset()

running = True
while running:
    steer, gas, brake = 0.0, 0.0, 0.0
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:  steer = -1.0
    if keys[pygame.K_RIGHT]: steer = +1.0
    if keys[pygame.K_UP]:    gas = 1.0
    if keys[pygame.K_DOWN]:  brake = 0.8

    action = np.array([steer, gas, brake], dtype=np.float32)

    # --- 📦 THE RECORDING: save picture + input as a pair ---
    np.save(f"data/frames/{frame_number:06d}.npy", obs)      # the picture
    writer.writerow([frame_number, steer, gas, brake])        # your input
    frame_number += 1

    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()

    if frame_number % 500 == 0:
        print(f"   ... {frame_number} frames saved")

env.close()
csv_file.close()
print(f"🏁 Done! Total frames saved: {frame_number}")
