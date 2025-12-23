# How the CNN Model Works in Snake AI

## Overview

The CNN model uses **Proximal Policy Optimization (PPO)** with a **Convolutional Neural Network (CNN)** policy to learn how to play Snake. The key difference from the MLP version is that it processes the game state as a **visual image** rather than a feature vector.

---

## 1. Observation Space (Image Representation)

The CNN model receives the game state as a **84×84×3 RGB image** (same format used in DeepMind's Atari DQN paper).

### Image Generation Process (`_generate_observation`)

```python
# Step 1: Create a 12×12 grid (board_size × board_size)
obs = np.zeros((12, 12), dtype=np.uint8)

# Step 2: Draw snake body with gradient intensity (head to tail)
# - Head region: brighter gray (200)
# - Tail region: darker gray (50)
obs[snake_body_positions] = np.linspace(200, 50, len(snake))

# Step 3: Convert to 3-channel RGB image
obs = np.stack((obs, obs, obs), axis=-1)  # Shape: (12, 12, 3)

# Step 4: Color-code important elements
obs[snake_head] = [0, 255, 0]    # Green = Head
obs[snake_tail] = [255, 0, 0]    # Red = Tail  
obs[food] = [0, 0, 255]          # Blue = Food

# Step 5: Upscale to 84×84 (7× magnification)
obs = np.repeat(np.repeat(obs, 7, axis=0), 7, axis=1)  # Shape: (84, 84, 3)
```

**Visual Representation:**
- **Black (0,0,0)**: Empty cells
- **Gray gradient (50-200)**: Snake body (brighter near head, darker near tail)
- **Green (0,255,0)**: Snake head
- **Red (255,0,0)**: Snake tail
- **Blue (0,0,255)**: Food

This visual encoding helps the CNN learn spatial patterns and relative positions.

---

## 2. CNN Architecture (CnnPolicy)

The model uses Stable-Baselines3's **`CnnPolicy`**, which implements a CNN architecture similar to DeepMind's DQN:

### Architecture Layers:

```
Input: (84, 84, 3) RGB Image
    ↓
Conv2D: 32 filters, 8×8 kernel, stride 4
    ↓ ReLU
Conv2D: 64 filters, 4×4 kernel, stride 2  
    ↓ ReLU
Conv2D: 64 filters, 3×3 kernel, stride 1
    ↓ ReLU
Flatten
    ↓
Dense: 512 units
    ↓ ReLU
    ├─→ Policy Head (Actor): 4 outputs (UP, LEFT, RIGHT, DOWN)
    └─→ Value Head (Critic): 1 output (state value estimate)
```

### What Each Layer Does:

1. **First Conv Layer**: Detects low-level features (edges, corners)
2. **Second Conv Layer**: Detects mid-level patterns (snake segments, food)
3. **Third Conv Layer**: Detects high-level spatial relationships (distance to food, collision risks)
4. **Fully Connected Layer**: Combines features for decision-making
5. **Policy Head**: Outputs probability distribution over 4 actions
6. **Value Head**: Estimates expected future reward from current state

---

## 3. Training Process (PPO Algorithm)

### Setup (`train_cnn.py`)

```python
model = MaskablePPO(
    "CnnPolicy",              # CNN architecture
    env,                      # Vectorized environment (32 parallel games)
    device="cuda",            # GPU acceleration
    n_steps=2048,             # Steps before updating
    batch_size=512,           # Batch size for training
    n_epochs=4,               # Epochs per update
    gamma=0.94,               # Discount factor
    learning_rate=2.5e-4,     # Initial learning rate (decays to 2.5e-6)
    clip_range=0.15           # PPO clipping range (decays to 0.025)
)
```

### Training Loop:

1. **Collect Experience**: 
   - Run 32 parallel games for 2048 steps each
   - Store (observation, action, reward, done) tuples

2. **Compute Advantages**:
   - Use value network to estimate returns
   - Calculate advantage: `A = returns - value_estimate`

3. **PPO Update** (4 epochs):
   - Sample mini-batches from collected experience
   - Compute policy loss with clipping:
     ```
     loss = min(
         ratio * advantage,
         clip(ratio, 1-ε, 1+ε) * advantage
     )
     ```
   - Update both policy and value networks

4. **Repeat**: Continue for 100 million timesteps

### Why Parallel Environments?

- **32 parallel games** run simultaneously
- Collects more diverse experience faster
- Reduces correlation between samples
- Speeds up training significantly

---

## 4. Reward System

The reward function guides the agent's learning:

### Reward Components:

1. **Food Eaten** (`food_obtained = True`):
   ```python
   reward = snake_size / grid_size
   # Example: snake_size=5, grid_size=144 → reward = 0.0347
   ```
   - Larger reward as snake grows longer
   - Encourages growth

2. **Moving Toward Food**:
   ```python
   if distance_to_food_decreased:
       reward = 0.1 / snake_size  # Small positive reward
   else:
       reward = -0.1 / snake_size  # Small negative reward
   ```
   - Encourages efficient pathfinding

3. **Game Over (Collision)**:
   ```python
   reward = -0.1 * pow(max_growth, (grid_size - snake_size) / max_growth)
   ```
   - Severe penalty for dying
   - Penalty is larger when snake is longer (more progress lost)

4. **Victory (Board Full)**:
   ```python
   reward = max_growth * 0.1  # Large positive reward
   ```
   - Highest reward for completing the board

### Reward Range:
- **Max Score**: ~86.1 (victory + growth rewards)
- **Min Score**: ~-14.1 (early death penalty)

---

## 5. Action Masking

The model uses **MaskablePPO**, which prevents invalid actions:

```python
def get_action_mask(self):
    # Returns [True, True, False, True] for valid actions
    # False = invalid (e.g., can't go opposite direction)
    return np.array([[self._check_action_validity(a) for a in range(4)]])
```

**Invalid Actions:**
- Moving directly opposite current direction (e.g., UP when going DOWN)
- Moving into wall or snake body

This prevents the agent from wasting time on impossible moves.

---

## 6. Inference (Making Decisions)

During gameplay (`test_cnn.py`):

```python
# Load trained model
model = MaskablePPO.load("trained_models_cnn/ppo_snake_final")

# Get current observation (84×84×3 image)
obs = env.reset()

# Predict action
action, _ = model.predict(
    obs, 
    action_masks=env.get_action_mask()  # Mask invalid actions
)

# Execute action
obs, reward, done, info = env.step(action)
```

### Decision Process:

1. **CNN processes image** → extracts spatial features
2. **Policy network** → outputs action probabilities
3. **Action masking** → filters out invalid actions
4. **Select action** → highest probability valid action
5. **Execute** → snake moves, get new observation

---

## 7. Key Advantages of CNN Approach

### vs. MLP Version:

1. **Spatial Understanding**: CNN naturally learns spatial relationships
2. **Visual Patterns**: Can recognize snake patterns, food positions, danger zones
3. **Translation Invariance**: Works regardless of absolute positions
4. **Feature Learning**: Automatically learns relevant features from pixels

### Why 84×84 Image Size?

- Standard size used in DeepMind's Atari DQN
- Large enough to preserve spatial information
- Small enough for efficient training
- 7× upscaling from 12×12 board provides smooth visualization

---

## 8. Training Configuration

### Hyperparameters:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `n_steps` | 2048 | Steps before updating policy |
| `batch_size` | 512 | Mini-batch size for updates |
| `n_epochs` | 4 | Training epochs per update |
| `gamma` | 0.94 | Discount factor for future rewards |
| `learning_rate` | 2.5e-4 → 2.5e-6 | Decays over time |
| `clip_range` | 0.15 → 0.025 | PPO clipping, decays over time |

### Learning Rate Schedule:

```python
lr_schedule = linear_schedule(2.5e-4, 2.5e-6)
# Starts high for fast learning
# Gradually decreases for fine-tuning
```

---

## Summary

The CNN model learns to play Snake by:

1. **Seeing** the game as a visual image (84×84 RGB)
2. **Processing** the image through convolutional layers to extract spatial features
3. **Learning** from rewards to maximize score and avoid death
4. **Predicting** the best action using learned visual patterns
5. **Masking** invalid actions to prevent impossible moves

The model trains on millions of game episodes, gradually improving its ability to navigate, find food, and avoid collisions through trial and error with visual feedback.

