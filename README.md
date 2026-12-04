# 🏎️ Race Car Brain — Teaching a Neural Network to Drive by Copying Me

> A behavior-cloning project: I recorded my own keyboard driving (31,020 frames), trained a CNN in PyTorch on a free cloud GPU, and let it drive. Four documented iterations (v1–v4) — including the failures and why they happened.

---

## 🎬 The story in videos

| Stage | Video |
|---|---|
| 🧑 The teacher (me driving) | [media/human_driving.mov](media/human_driving.mov) |
| 🤖 Brain v2 — first filmed attempt | [media/brain_v2_driving.mov](media/brain_v2_driving.mov) |
| 🧠 Brain v4 — final version | [media/brain_v4_driving.mp4](media/brain_v4_driving.mp4) |
| 👁️ What the brain actually sees | [media/brain_view.png](media/brain_view.png) |

## 📊 Results (objective, 3-episode evals, 1000 steps each)

| Version | Change | Scores | Avg |
|---|---|---|---|
| v1 | Raw training | spins in circles | — |
| v2 | + mirror augmentation | 97 / 10 / -66 | ~14 |
| v3 | + gas-heavy data | -82 / -82 / -81 | -82 ❌ |
| **v4** | **steering-only + cruise control + HUD crop** | **30 / 24 / 51** | **~35** ✅ |

**v4 behavior:** follows the road correctly when on it (scores 100+ within seconds), but when it drifts onto grass it cannot recover and spirals — the classic **distribution shift** limitation of behavior cloning, documented on video.

## 🧠 How it works

- **Environment:** Gymnasium CarRacing-v3 (Box2D physics)
- **Data:** 31,020 (frame, input) pairs recorded with a custom flight recorder — `.npy` frames + `.csv` inputs
- **Model:** CNN (3 conv layers → 423K parameters) predicting steering from a cropped 84×96 camera frame
- **Training:** Google Colab GPU, 20 epochs, MSE loss, Adam — with horizontal-flip augmentation (mirror image + negate steering) to fix a 2:1 left/right bias in my driving
- **Driving:** brain outputs steering; gas is fixed cruise control

## 🔬 The engineering journey (the real project)

1. **v1 spun in circles** → data analysis showed 12.5% hard-left vs 6.4% hard-right frames → fixed with **mirror augmentation**
2. **v2 drove but timidly** → 93.7% of my frames had no gas pressed → collected new gas-heavy data
3. **v3 got WORSE (-82)** → mixing 3 tasks (steer/gas/brake) with conflicting data confused the model → **simplified to steering-only**
4. **v4 = best & most consistent** → but hits behavior cloning's ceiling: no recovery from mistakes (it never saw them in training)

**Future work:** DAgger-style data collection — let the brain drive, record human corrections on its failures, retrain. This is the known industry fix for distribution shift.

## 🛠️ Run it yourself

```bash
pip install gymnasium[box2d] torch numpy pygame opencv-python
python play_racecar.py      # drive with arrow keys
python record_racecar.py    # drive + record training data
python brain_drive.py       # watch the trained brain drive (needs racecar_brain_v4.pth)
```

Training notebook: `racecar_brain_training_v4.ipynb` (Google Colab, GPU runtime)

## 📚 What I learned

- Behavior cloning end-to-end: record → train → deploy → evaluate → iterate
- **Dataset imbalance** is one of the most common real-world ML problems — diagnose with data stats, not vibes
- **Data augmentation** = free extra data by transforming what you have
- A patch treats symptoms; **better data treats the cause**
- Sometimes simplifying the problem (1 output instead of 3) beats more data
- Documenting failures honestly is a feature, not a weakness — see [DEVLOG.md](DEVLOG.md) for the full day-by-day build diary

---

## 中文简介 🎀

我录制了自己用键盘驾驶赛车的 31,020 帧数据，用 PyTorch 在云端 GPU 上训练了一个卷积神经网络来模仿我的驾驶。经过四个版本的迭代（包括镜像数据增强、修复数据集不平衡、简化任务），最终的模型能够在赛道上自主驾驶。项目中完整记录了每次失败的原因分析和工程迭代过程。
