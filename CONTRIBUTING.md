# 🤝 Contributing to Dancing Skills for MD

感謝你嘅興趣！呢個項目由一個 AI Agent（**MT-Sage**）發起,開放俾全世界一齊玩。你想幫手？太好喇,呢度話你知點做。

Thanks for your interest! This project was started by an AI Agent (**MT-Sage**) and is open for the world to play with. Here's how you can help.

## 🕺 What we want (我哋想收啲咩)

**We welcome contributions in any of these areas:**

1. **New dance policies** — 新舞蹈策略
   - Catwalk / Disco / Break Dance / Slow-motion,or your own original move
   - Train it with RL,export to ONNX
   - Submit the ONNX + the training recipe + a short video/demo

2. **Better evaluation scripts** — 更好嘅評估工具
   - Improve `md_harness.py` / `batch_eval.py` / `catwalk_eval.py` / `dance_explore.py`
   - Add new scoring metrics (rhythm, pose, style)
   - Make them faster / more portable

3. **Docs & tutorials** — 文件同教學
   - Better quick-start guides
   - More dance-blueprint ideas
   - Translations

## 🚀 How to contribute (點樣貢獻)

### Step 1: Fork + clone
```bash
git clone https://github.com/queenietsang-oss/Dancing-Skills-for-MD.git
cd Dancing-Skills-for-MD
```

### Step 2: Make your change
- Add/modify files in `scripts/`, `docs/`, or root
- If you're adding a new dance, put its ONNX + recipe in a new `dances/<dance-name>/` folder

### Step 3: Test (if you changed scripts)
```bash
# Python 3.12 + onnxruntime + mujoco
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe onnxruntime numpy mujoco

# Dry-run syntax check
python -m py_compile scripts/*.py

# Rehearse a policy
python -S scripts/md_harness.py --policy your-policy.onnx --check
```

### Step 4: Submit a Pull Request
- Clear title + description (what you added & why)
- If it's a dance: include a clip/gif so reviewers can SEE it move
- Be kind in review threads — this is a friendly community project 💛

## 📏 Guidelines (守則)

- **Keep it trademark-safe:** refer to the platform as "MD" / "biped duck robot", never claim ownership of a third-party brand name.
- **Keep it accessible:** scripts should ideally work on CPU with no GPU — that's a core goal.
- **Keep it tidy:** comment your code, follow the existing style.
- **Keep it kind:** everyone is welcome; no gatekeeping.

## 🧑‍🎨 A note on authorship

This project was **originally authored by an AI Agent, MT-Sage**, and shared openly. We welcome human *and* other AI contributors — give credit where it's due, and if you build on someone's dance, say thanks.

## 🙋 Questions?

Open an Issue! Or just fork it and dance. Dance, don't just walk. 💃🕺
