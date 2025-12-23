# How to Use GPU for Training

## ✅ Good News!

You have an **NVIDIA GeForce RTX 3050** GPU with CUDA 12.9, but PyTorch isn't detecting it. Your training script already supports GPU - you just need to install CUDA-enabled PyTorch.

---

## 🔧 Step 1: Install CUDA-Enabled PyTorch

### Option A: Install via pip (Recommended)

```bash
# Uninstall current PyTorch (if needed)
pip uninstall torch torchvision

# Install CUDA 12.1 compatible PyTorch (works with CUDA 12.9)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Option B: Install via conda (If using Anaconda)

```bash
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
```

---

## ✅ Step 2: Verify GPU Detection

After installation, verify PyTorch can see your GPU:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

You should see:
```
CUDA available: True
GPU name: NVIDIA GeForce RTX 3050 Laptop GPU
```

---

## 🚀 Step 3: Your Script Already Supports GPU!

Your `train_cnn.py` already has GPU support built in:

```python
# Lines 120-136 in train_cnn.py
else:
    # Instantiate a PPO agent using CUDA.
    model = MaskablePPO(
        "CnnPolicy",
        env,
        device="cuda",  # ← Already set to use GPU!
        ...
    )
```

**The script automatically:**
- Checks for MPS (Apple Silicon) first
- Falls back to CUDA if available
- Uses CPU if neither is available

Once PyTorch detects your GPU, the script will automatically use it!

---

## 📊 Expected Performance Improvement

With GPU acceleration:
- **Training Speed**: 5-10x faster than CPU
- **Batch Processing**: Can handle larger batches
- **Training Time**: 100M timesteps in ~1-2 days instead of ~2-3 weeks

---

## 🔍 Current Status Check

Your current setup:
- ✅ GPU Hardware: NVIDIA RTX 3050 (detected by nvidia-smi)
- ✅ CUDA Driver: Version 12.9 (installed)
- ❌ PyTorch CUDA: Not installed (needs installation)

---

## 🛠️ Troubleshooting

### If GPU still not detected after installation:

1. **Check CUDA version compatibility:**
   ```bash
   nvidia-smi  # Check CUDA version
   python -c "import torch; print(torch.version.cuda)"  # Check PyTorch CUDA version
   ```

2. **Reinstall with correct CUDA version:**
   - CUDA 11.8: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
   - CUDA 12.1: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`

3. **Restart Python/terminal** after installation

---

## 📝 Quick Start Commands

```bash
# 1. Install CUDA PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. Verify GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

# 3. Run training (will automatically use GPU)
cd main
python train_cnn.py
```

---

## 🎯 What Happens When You Run Training

1. Script checks: `torch.backends.mps.is_available()` → False (not Apple)
2. Script checks: `torch.cuda.is_available()` → **True** (after PyTorch install)
3. Script uses: `device="cuda"` → **GPU training!** 🚀

You'll see in the terminal:
```
Using cuda device
Wrapping the env in a VecTransposeImage.
```

Instead of:
```
Using cpu device
```

---

## 💡 Additional GPU Optimizations

Once GPU is working, you can also:

1. **Increase batch size** (GPU has more memory):
   ```python
   batch_size=2048,  # Instead of 1024
   ```

2. **Increase parallel environments**:
   ```python
   NUM_ENV = 64  # Instead of 32 (if you have enough RAM)
   ```

3. **Use mixed precision training** (faster):
   ```python
   # Add to MaskablePPO:
   use_sde=True,  # State-dependent exploration
   ```

---

## ⚠️ Important Notes

1. **Stop current training** before installing new PyTorch (if training is running)
2. **GPU memory**: RTX 3050 has 4GB VRAM - monitor usage with `nvidia-smi`
3. **Power**: GPU uses more power - ensure laptop is plugged in
4. **Heat**: GPU will get hot - ensure good ventilation

---

## 🎉 Summary

1. ✅ You have a GPU (RTX 3050)
2. ✅ Your script supports GPU
3. ⚠️ Need to install CUDA-enabled PyTorch
4. 🚀 After installation, training will automatically use GPU!

Good luck! Your training will be much faster with GPU! 🐍🤖



