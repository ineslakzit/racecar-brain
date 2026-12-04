# 🏎️ PROJECT 1A, Step 1 — Human drives the race car
# Arrow keys:  LEFT/RIGHT = steer   UP = gas   DOWN = brake
# Close the window to quit.
# Run it with:  python3 play_racecar.py

import gymnasium as gym   # the "game worlds for AI" library
import pygame             # the library that draws the window and reads keys
import numpy as np        # the fast grid-of-numbers library

# Create the race car world. render_mode="human" = show it on YOUR screen.
env = gym.make("CarRacing-v3", render_mode="human")
obs, info = env.reset()   # build a fresh random track, put the car at the start

print("🏎️ Drive! LEFT/RIGHT steer, UP gas, DOWN brake. Close window to quit.")

running = True
while running:
    # --- read your keyboard ---
    steer, gas, brake = 0.0, 0.0, 0.0
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:  steer = -1.0   # full left
    if keys[pygame.K_RIGHT]: steer = +1.0   # full right
    if keys[pygame.K_UP]:    gas = 1.0      # full gas
    if keys[pygame.K_DOWN]:  brake = 0.8    # strong brake

    # --- send your command to the world, get the new picture back ---
    action = np.array([steer, gas, brake], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:   # car went off track or finished → new track
        obs, info = env.reset()

env.close()
print("Nice driving, human. 🏁")
