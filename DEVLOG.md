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

## 2026-12-04 — Brain v2 trained (GPU + mirror trick)

**What I did:**
- Re-ran training on Colab with GPU enabled (caught and fixed a CPU fallback)
- 20 epochs with mirror augmentation: wrongness 0.0422 → 0.0141
- Reality check: frame 11823 brain [-1.1] vs human [-1.0] — hard-left matched

**What I learned:**
- Always verify the hardware line ("Brain built on cuda") — CPU fallback is 50x slower
- Augmentation = free extra data by transforming what you already have

## 2026-12-04 — Brain v2 drives (objective eval)

**Result:** 3 headless test episodes, 1000 steps each, ZERO crashes.
Scores: 97 / 10 / -66 (varies by random track; gas floor 0.3 = slow driving).

**Diagnosis for v3:** dataset had 93.7% no-gas frames → timid brain.
Plan: record v3 data holding gas constantly, retrain.

**What I learned:**
- Evaluate with numbers, not vibes
- A patch (gas floor) treats symptoms; better data treats the cause

## 2026-12-04 — v3 failed (-82 avg), root cause + v4 plan

**What happened:** v3 (steer+gas+brake with mixed old/new data) consistently scored ~-82 — systematic failure.
**Root cause:** 3 jobs at once with conflicting data (94% coasting + new all-gas data) confused gas control.
**v4 fix:** brain learns ONLY steering; gas = cruise control; crop dashboard bar (it broke mirror consistency).
**Lesson:** simplify the problem — one job per brain. Slightly higher training loss can still mean better driving.
