# How to Improve the CNN Snake AI Model

This guide covers various modifications you can make to improve the model's performance.

---

## 1. **Reward Function Tuning** (Most Impactful)

The reward function directly guides what the agent learns. Modify `snake_game_custom_wrapper_cnn.py`:

### Current Reward Structure:
```python
# Food eaten: reward = snake_size / grid_size
# Moving toward food: +0.1/snake_size
# Moving away: -0.1/snake_size
# Game over: -0.1 * pow(max_growth, ...)
```

### Improvement Ideas:

#### A. **Increase Food Reward**
```python
# In _generate_observation or step function
elif info["food_obtained"]:
    reward = info["snake_size"] / self.grid_size * 2.0  # 2x reward
    # Or constant reward
    reward = 1.0  # Fixed reward per food
```

#### B. **Add Distance-Based Reward**
```python
# Reward for getting closer to food
distance_to_food = np.linalg.norm(info["snake_head_pos"] - info["food_pos"])
prev_distance = np.linalg.norm(info["prev_snake_head_pos"] - info["food_pos"])
distance_reward = (prev_distance - distance_to_food) / self.board_size
reward += distance_reward * 0.5
```

#### C. **Add Survival Bonus**
```python
# Small reward for surviving each step (encourages exploration)
reward += 0.01  # Small survival bonus
```

#### D. **Penalize Inefficient Movement**
```python
# Penalize if snake is moving in circles
if self.reward_step_counter > self.grid_size:
    reward -= 0.1  # Penalty for taking too long
```

#### E. **Reward for Long Snake**
```python
# Bonus for maintaining long snake
reward += info["snake_size"] * 0.001  # Small bonus per body segment
```

---

## 2. **Hyperparameter Tuning**

Modify `train_cnn.py`:

### A. **Learning Rate**
```python
# Current: 2.5e-4 → 2.5e-6
# Try:
lr_schedule = linear_schedule(3e-4, 1e-6)  # Higher initial LR
# Or constant:
learning_rate=2.5e-4  # Fixed learning rate
```

### B. **Discount Factor (Gamma)**
```python
# Current: gamma=0.94
# Higher = more importance on future rewards
gamma=0.97  # Try 0.95-0.99
```

### C. **PPO Clipping Range**
```python
# Current: 0.15 → 0.025
# Higher = more exploration
clip_range_schedule = linear_schedule(0.2, 0.05)  # More aggressive updates
```

### D. **Batch Size & Steps**
```python
# Current: n_steps=2048, batch_size=512
# More steps = more stable but slower
n_steps=4096,  # Collect more experience
batch_size=1024,  # Larger batches
n_epochs=10,  # More training epochs per update
```

### E. **Value Function Coefficient**
```python
# Add to MaskablePPO:
vf_coef=0.5,  # Weight for value loss (default 0.5)
ent_coef=0.01,  # Entropy bonus (encourages exploration)
```

---

## 3. **Observation Space Improvements**

Modify `_generate_observation()` in `snake_game_custom_wrapper_cnn.py`:

### A. **Add Direction Information**
```python
def _generate_observation(self):
    obs = np.zeros((self.game.board_size, self.game.board_size, 3), dtype=np.uint8)
    
    # Add direction channel (4th channel)
    direction_channel = np.zeros((self.game.board_size, self.game.board_size))
    direction_map = {"UP": 0, "DOWN": 1, "LEFT": 2, "RIGHT": 3}
    direction_channel.fill(direction_map[self.game.direction] / 3.0 * 255)
    
    # ... existing code ...
    obs = np.concatenate([obs, direction_channel[..., np.newaxis]], axis=-1)
    # Now shape is (84, 84, 4)
```

### B. **Add Distance Heatmap**
```python
# Add channel showing distance to food
food_distance = np.zeros((self.game.board_size, self.game.board_size))
for i in range(self.game.board_size):
    for j in range(self.game.board_size):
        dist = np.linalg.norm([i, j] - np.array(self.game.food))
        food_distance[i, j] = min(dist / self.board_size * 255, 255)
obs = np.concatenate([obs, food_distance[..., np.newaxis]], axis=-1)
```

### C. **Add Danger Zones**
```python
# Highlight cells that would cause collision
danger_map = np.zeros((self.game.board_size, self.game.board_size))
# Mark walls and body as danger zones
# ... danger detection code ...
```

### D. **Change Color Scheme**
```python
# Use more distinct colors for better feature learning
obs[tuple(self.game.snake[0])] = [255, 255, 0]  # Yellow head
obs[self.game.food] = [255, 0, 255]  # Magenta food
```

### E. **Add Frame Stacking**
```python
# Include previous frames for temporal information
# Modify observation_space to (84, 84, 9) for 3 frames
# Use FrameStack wrapper from stable-baselines3
```

---

## 4. **CNN Architecture Modifications**

Create a custom policy in `train_cnn.py`:

### A. **Custom CNN Policy**
```python
from stable_baselines3.common.torch_layers import NatureCNN
from torch import nn

class CustomCNN(NatureCNN):
    def __init__(self, observation_space, features_dim: int = 512):
        super().__init__(observation_space, features_dim)
        # Add more layers
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1),  # Extra layer
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, features_dim),
            nn.ReLU(),
            nn.Linear(features_dim, features_dim),  # Extra FC layer
        )

# Use custom policy:
from stable_baselines3.common.policies import ActorCriticPolicy
policy_kwargs = dict(
    features_extractor_class=CustomCNN,
    features_extractor_kwargs=dict(features_dim=512),
)
model = MaskablePPO("CnnPolicy", env, policy_kwargs=policy_kwargs, ...)
```

### B. **Attention Mechanism**
```python
# Add attention to focus on important regions (food, head)
# Requires custom CNN implementation
```

---

## 5. **Training Configuration**

### A. **More Parallel Environments**
```python
# Current: NUM_ENV = 32
NUM_ENV = 64  # More parallel games = faster training
# Warning: Uses more memory
```

### B. **Curriculum Learning**
```python
# Start with easier board sizes, gradually increase
def make_env(seed=0, board_size=8):  # Start small
    def _init():
        env = SnakeEnv(seed=seed, board_size=board_size)
        # ...
    return _init

# Gradually increase board_size during training
```

### C. **Prioritized Experience Replay**
```python
# Use PPO with importance sampling
# Or switch to SAC/DQN which support replay buffers
```

### D. **Early Stopping**
```python
from stable_baselines3.common.callbacks import EvalCallback

eval_env = SnakeEnv()
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path='./best_model/',
    log_path='./logs/',
    eval_freq=10000,
    deterministic=True,
    render=False
)
model.learn(total_timesteps=int(100000000), callback=[checkpoint_callback, eval_callback])
```

---

## 6. **Environment Modifications**

### A. **Board Size**
```python
# Larger board = harder but more interesting
env = SnakeEnv(board_size=15)  # Instead of 12
```

### B. **Step Limit**
```python
# Adjust step limit for longer/shorter games
if limit_step:
    self.step_limit = self.grid_size * 6  # More steps (was 4)
```

### C. **Initial Snake Length**
```python
# In snake_game.py, modify reset():
self.snake = [(self.board_size // 2 + i, self.board_size // 2) 
              for i in range(3, -3, -1)]  # Start with 6 segments
```

---

## 7. **Data Augmentation**

### A. **Random Rotations**
```python
# Rotate observation randomly (90, 180, 270 degrees)
# Helps model learn rotation-invariant patterns
```

### B. **Color Jitter**
```python
# Slightly modify colors randomly
# Improves robustness to visual variations
```

---

## 8. **Advanced Techniques**

### A. **Population-Based Training**
```python
# Train multiple models with different hyperparameters
# Keep best performing ones
```

### B. **Self-Play**
```python
# Train against itself (if multi-agent version)
# Continuously improves
```

### C. **Reward Shaping**
```python
# Gradually change reward function during training
# Start with simple rewards, add complexity later
```

### D. **Imitation Learning**
```python
# Pre-train on expert demonstrations
# Then fine-tune with RL
```

---

## 9. **Quick Wins (Easy Improvements)**

### 1. **Increase Food Reward** (5 minutes)
```python
# In snake_game_custom_wrapper_cnn.py, line 71:
reward = info["snake_size"] / self.grid_size * 3.0  # 3x reward
```

### 2. **Add Survival Bonus** (5 minutes)
```python
# In step function, after line 81:
reward += 0.02  # Small bonus for each step survived
```

### 3. **Increase Gamma** (1 minute)
```python
# In train_cnn.py, line 84:
gamma=0.97,  # More long-term thinking
```

### 4. **More Training Epochs** (1 minute)
```python
# In train_cnn.py, line 83:
n_epochs=10,  # More learning per update
```

### 5. **Better Distance Reward** (10 minutes)
```python
# In step function:
distance_improvement = prev_distance - distance_to_food
reward += distance_improvement * 0.5  # Reward getting closer
```

---

## 10. **Testing Improvements**

After making changes:

1. **Train a shorter test run** (1-10M timesteps)
2. **Compare metrics**:
   - Episode reward
   - Episode length
   - Training stability
3. **Test the model**:
   ```bash
   python test_cnn.py
   ```
4. **Compare with baseline**:
   - Average score
   - Max score
   - Game completion rate

---

## 11. **Recommended Improvement Order**

1. **Start with reward function** (biggest impact)
   - Increase food reward
   - Add distance-based reward
   - Add survival bonus

2. **Tune hyperparameters**
   - Increase gamma
   - Adjust learning rate
   - Increase batch size if memory allows

3. **Improve observations**
   - Add direction information
   - Better color scheme

4. **Advanced architecture**
   - Custom CNN
   - Frame stacking

5. **Training improvements**
   - More environments
   - Curriculum learning
   - Early stopping

---

## 12. **Monitoring Improvements**

Use TensorBoard to track:
- `rollout/ep_rew_mean` - Should increase
- `rollout/ep_len_mean` - Should increase
- `train/loss` - Should decrease
- `train/explained_variance` - Should increase (closer to 1)

Compare these metrics before and after changes to see improvement.

---

## Example: Complete Improved Configuration

```python
# train_cnn.py
model = MaskablePPO(
    "CnnPolicy",
    env,
    device="cuda",
    verbose=1,
    n_steps=4096,        # More steps
    batch_size=1024,     # Larger batch
    n_epochs=10,         # More epochs
    gamma=0.97,          # Higher discount
    learning_rate=linear_schedule(3e-4, 1e-6),
    clip_range=linear_schedule(0.2, 0.05),
    vf_coef=0.5,
    ent_coef=0.01,       # Encourage exploration
    tensorboard_log=LOG_DIR
)
```

```python
# snake_game_custom_wrapper_cnn.py - Improved rewards
elif info["food_obtained"]:
    reward = 1.0  # Fixed high reward
    self.reward_step_counter = 0
else:
    # Better distance reward
    distance_to_food = np.linalg.norm(info["snake_head_pos"] - info["food_pos"])
    prev_distance = np.linalg.norm(info["prev_snake_head_pos"] - info["food_pos"])
    distance_reward = (prev_distance - distance_to_food) / self.board_size * 2.0
    reward = distance_reward + 0.01  # Survival bonus
```

---

## Tips

- **Make one change at a time** to understand what helps
- **Keep a baseline** to compare against
- **Use TensorBoard** to visualize improvements
- **Test thoroughly** before long training runs
- **Document changes** so you can reproduce results

Good luck improving your model! 🐍🤖

