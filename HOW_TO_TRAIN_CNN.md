# How to Use train_cnn.py

## Prerequisites

### 1. Install Required Packages

First, make sure you have all dependencies installed:

```bash
# Navigate to project root
cd C:\machine_learning\snake-ai-master

# Install dependencies
pip install -r requirements.txt
```

**Required packages:**
- `gym==0.26.0` - Reinforcement learning environment
- `stable-baselines3==1.8.0` - PPO implementation
- `sb3-contrib==1.8.0` - MaskablePPO for action masking
- `pygame>=2.1.0` - Game rendering
- `torch` - Deep learning framework (for CNN)

### 2. GPU Setup (Optional but Recommended)

For faster training, you can use:
- **NVIDIA GPU**: Install CUDA-enabled PyTorch
- **Apple Silicon (M1/M2)**: Uses MPS (Metal Performance Shaders) automatically
- **CPU**: Will work but much slower

---

## Basic Usage

### Step 1: Navigate to Main Directory

```bash
cd main
```

### Step 2: Run Training

```bash
python train_cnn.py
```

That's it! The script will automatically:
- Detect your hardware (CUDA/MPS/CPU)
- Create necessary directories
- Start training with 32 parallel environments

---

## What the Script Does

### 1. **Environment Setup**
- Creates 32 parallel Snake game environments (64 if using Apple MPS)
- Each environment runs independently with different random seeds
- Wraps environments with action masking (prevents invalid moves)

### 2. **Model Initialization**
- Creates a `MaskablePPO` agent with `CnnPolicy`
- Uses CNN architecture to process 84×84×3 RGB images
- Automatically selects device:
  - `"mps"` - Apple Silicon GPUs
  - `"cuda"` - NVIDIA GPUs
  - `"cpu"` - Fallback

### 3. **Training Configuration**

| Parameter | Value | Description |
|-----------|-------|-------------|
| `n_steps` | 2048 | Steps collected before updating |
| `batch_size` | 512 (or 4096 for MPS) | Mini-batch size |
| `n_epochs` | 4 | Training epochs per update |
| `gamma` | 0.94 | Discount factor |
| `learning_rate` | 2.5e-4 → 2.5e-6 | Decays linearly |
| `clip_range` | 0.15 → 0.025 | PPO clipping, decays linearly |
| `total_timesteps` | 100,000,000 | Total training steps |

### 4. **Training Process**
- Runs for **100 million timesteps**
- Saves checkpoints every **500,000 steps** (15625 × 32 environments)
- Logs training progress to TensorBoard
- Saves final model at the end

---

## Output Files

### Training Logs

**Location**: `main/trained_models_cnn/training_log.txt` (or `trained_models_cnn_mps/` for Apple Silicon)

Contains:
- Training progress
- Episode statistics
- Loss values
- Performance metrics

### Model Checkpoints

**Location**: `main/trained_models_cnn/` (or `trained_models_cnn_mps/`)

Files:
- `ppo_snake_XXXXX_steps.zip` - Checkpoints during training
- `ppo_snake_final.zip` - Final trained model

**Checkpoint naming**: `ppo_snake_500000_steps.zip`, `ppo_snake_1000000_steps.zip`, etc.

### TensorBoard Logs

**Location**: `main/logs/PPO_CNN/` (or `PPO_CNN_MPS_AUGMENT/`)

View training curves:
```bash
cd main
tensorboard --logdir=logs/
```

Then open `http://localhost:6006/` in your browser.

**Metrics tracked:**
- Episode reward
- Episode length
- Policy loss
- Value loss
- Learning rate
- Entropy

---

## Monitoring Training Progress

### Option 1: TensorBoard (Recommended)

```bash
# In a separate terminal
cd main
tensorboard --logdir=logs/
```

Opens interactive dashboard with:
- Training curves
- Real-time metrics
- Performance graphs

### Option 2: Check Log File

```bash
# View the training log
cat main/trained_models_cnn/training_log.txt

# Or on Windows PowerShell
Get-Content main/trained_models_cnn/training_log.txt -Tail 50
```

### Option 3: Test Checkpoints

While training, you can test intermediate checkpoints:

```python
# In test_cnn.py, change MODEL_PATH to:
MODEL_PATH = r"trained_models_cnn/ppo_snake_500000_steps"
```

Then run:
```bash
python test_cnn.py
```

---

## Training Time Estimates

**Note**: Training 100 million timesteps takes a **very long time**!

| Hardware | Estimated Time |
|----------|---------------|
| CPU | ~2-3 weeks |
| NVIDIA GPU (mid-range) | ~2-3 days |
| NVIDIA GPU (high-end) | ~1-2 days |
| Apple M1/M2 | ~3-5 days |

**Recommendation**: Start with a shorter training run to test:

```python
# In train_cnn.py, line 107, change:
total_timesteps=int(10000000)  # 10M instead of 100M
```

---

## Customization Options

### 1. Change Training Duration

Edit line 107 in `train_cnn.py`:

```python
model.learn(
    total_timesteps=int(10000000),  # Change this value
    callback=[checkpoint_callback]
)
```

### 2. Adjust Number of Parallel Environments

Edit lines 15-18 in `train_cnn.py`:

```python
NUM_ENV = 16  # Reduce for less memory usage
# or
NUM_ENV = 64  # Increase for faster training (if you have resources)
```

### 3. Change Checkpoint Frequency

Edit line 97 in `train_cnn.py`:

```python
checkpoint_interval = 7812  # More frequent checkpoints (every 250k steps)
# or
checkpoint_interval = 31250  # Less frequent (every 1M steps)
```

### 4. Modify Hyperparameters

Edit lines 72-87 in `train_cnn.py`:

```python
model = MaskablePPO(
    "CnnPolicy",
    env,
    device="cuda",
    verbose=1,
    n_steps=2048,        # Change step collection
    batch_size=256,      # Change batch size
    n_epochs=4,          # Change training epochs
    gamma=0.95,          # Change discount factor
    learning_rate=3e-4,  # Change learning rate
    clip_range=0.2,      # Change PPO clip range
    tensorboard_log=LOG_DIR
)
```

### 5. Change Board Size

Edit the environment creation in `make_env()` function (line 38):

```python
env = SnakeEnv(seed=seed, board_size=10)  # Smaller board
# or
env = SnakeEnv(seed=seed, board_size=15)  # Larger board
```

---

## Common Issues and Solutions

### 1. Out of Memory Error

**Solution**: Reduce `NUM_ENV` or `batch_size`

```python
NUM_ENV = 16  # Instead of 32
batch_size = 256  # Instead of 512
```

### 2. CUDA Not Available

**Solution**: The script will automatically fall back to CPU, but it's much slower.

Install CUDA-enabled PyTorch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 3. Training Too Slow

**Solutions**:
- Use GPU if available
- Increase `NUM_ENV` (more parallel environments)
- Reduce `total_timesteps` for testing
- Use smaller `batch_size` if memory constrained

### 4. Want to Resume Training

The script doesn't support resuming by default. To resume:

```python
# Load existing model
model = MaskablePPO.load("trained_models_cnn/ppo_snake_5000000_steps")

# Continue training
model.learn(
    total_timesteps=int(100000000),
    callback=[checkpoint_callback],
    reset_num_timesteps=False  # Don't reset timestep counter
)
```

---

## Quick Start Example

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Navigate to main directory
cd main

# 3. Start training
python train_cnn.py

# 4. In another terminal, monitor progress
tensorboard --logdir=logs/

# 5. After training completes, test the model
python test_cnn.py
```

---

## Stopping Training

To stop training:
- Press `Ctrl+C` in the terminal
- The current checkpoint will be saved (if it was time for one)
- You can resume from the last checkpoint (see "Resume Training" above)

---

## Next Steps After Training

1. **Test the Model**:
   ```bash
   python test_cnn.py
   ```

2. **Compare Performance**:
   - Check average score in test output
   - Compare with MLP version: `python test_mlp.py`

3. **Analyze Results**:
   - View TensorBoard logs
   - Check training log file
   - Test different checkpoints to see progression

4. **Fine-tune** (if needed):
   - Adjust hyperparameters
   - Retrain with different settings
   - Experiment with reward functions

