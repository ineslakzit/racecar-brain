# 📓 DEVLOG — Project 1: Race Car Brain
> My build diary. What I did, what broke, what I learned.

## 2026-12-01 — Day 1: The world runs

**Goal:** Get the CarRacing world running on my Mac and drive it manually.

**What I did:**
- Installed gymnasium, box2d, pygame (physics engine compiled from source — needed `swig` on PATH)
- Wrote `play_racecar.py`: keyboard input → world → arrow-key driving

**What broke (and how I fixed it):**
- 🐛 Window kept dying: `AttributeError: 'list' object has no attribute 'astype'`
  → The world expects actions as NumPy arrays, not plain Python lists.
  → Fix: `np.array([steer, gas, brake], dtype=np.float32)`

**What I learned:**
- The car's camera is a (96, 96, 3) grid of numbers — 27,648 numbers per frame
- Code runs top to bottom, like a recipe
- Debugging loop: break → read the last error line → change ONE thing → test again

**Next:** Record my driving (frames + inputs) into a training dataset.

## 2026-12-03 — Day 2: Dataset collected 📦

**Goal:** Record human driving data for training.

**What I did:**
- Screen-recorded 2 laps (kept the best one: media/human_driving.mov) — "before" footage
- Built the flight recorder (record_racecar.py): saves frame pictures (.npy) + inputs (.csv) as pairs
- Drove ~15 minutes across multiple random tracks

**Result:**
- ✅ 22,428 frames + 22,428 matching inputs (verified 1:1 pairing)
- ✅ 614 MB dataset, healthy
- ✅ Visualized samples (media/brain_view.png) — the brain's raw view

**What I learned:**
- The dataset reflects the teacher — wobbly human steering becomes wobbly brain steering
- .npy = numbers for computers, .mov = pictures for humans

**Next:** Build the brain (PyTorch CNN) and train it on this dataset.

## 2026-12-04 — Day 3: First brain trained + first failure analyzed

**What I did:**
- Uploaded dataset (22,428 pairs) to Colab, trained CNN (519,463 knobs) on free GPU
- Wrongness 0.0367 → 0.0145 over 10 epochs
- Tested brain driving → 🌀 spins in circles

**Root cause analysis (data stats):**
- hard LEFT 12.5% vs hard RIGHT 6.4% — biased teacher = biased brain
- 93.7% of frames had no gas pressed (coasting teacher)

**Fix (v2):**
- 🪞 Mirror augmentation: flip image + negate steering → doubles dataset, balances left/right
- 20 epochs instead of 10

**What I learned:**
- Dataset imbalance is one of the most common real-world ML problems
- Iterating: train → test → find weakness → fix data → retrain. This IS the job.
