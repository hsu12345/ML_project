# Reward Function and Gamma - Complete Guide

## 📍 Locations

### 1. **Reward Function Definition**
**File:** `main/snake_game_custom_wrapper_cnn.py`  
**Method:** `step()` (lines 46-86)

### 2. **Gamma Parameter**
**File:** `main/train_cnn.py`  
**Line:** 84 (inside `MaskablePPO` initialization)

---

## 🎯 Reward Function Breakdown

The reward function is defined in the `step()` method of `SnakeEnv` class:

```python
def step(self, action):
    self.done, info = self.game.step(action)
    obs = self._generate_observation()
    
    reward = 0.0  # Initialize reward
    self.reward_step_counter += 1
    
    # ============================================
    # REWARD CALCULATION LOGIC
    # ============================================
    
    # 1. VICTORY REWARD (Line 53-58)
    if info["snake_size"] == self.grid_size:  # Snake fills entire board
        reward = self.max_growth * 0.1  # Large positive reward
        self.done = True
        return obs, reward, self.done, info
    
    # 2. STEP LIMIT CHECK (Line 60-62)
    if self.reward_step_counter > self.step_limit:
        self.reward_step_counter = 0
        self.done = True
    
    # 3. GAME OVER PENALTY (Line 64-68)
    if self.done:  # Snake hit wall or itself
        reward = -math.pow(self.max_growth, (self.grid_size - info["snake_size"]) / self.max_growth)
        reward = reward * 0.1  # Scale penalty
        return obs, reward, self.done, info
    
    # 4. FOOD EATEN REWARD (Line 70-72)
    elif info["food_obtained"]:
        reward = info["snake_size"] / self.grid_size
        # Example: snake_size=5, grid_size=144 → reward = 0.0347
        self.reward_step_counter = 0
    
    # 5. DISTANCE-BASED REWARD (Line 74-81)
    else:
        # Moving toward food = positive reward
        if np.linalg.norm(info["snake_head_pos"] - info["food_pos"]) < \
           np.linalg.norm(info["prev_snake_head_pos"] - info["food_pos"]):
            reward = 1 / info["snake_size"]  # Small positive
        else:
            reward = -1 / info["snake_size"]  # Small negative
        reward = reward * 0.1  # Scale down
    
    return obs, reward, self.done, info
```

### Reward Values Summary:

| Situation | Reward Calculation | Example Value |
|-----------|-------------------|---------------|
| **Victory** (board full) | `max_growth * 0.1` | ~14.1 |
| **Game Over** (collision) | `-pow(max_growth, ...) * 0.1` | -1.0 to -14.1 |
| **Food Eaten** | `snake_size / grid_size` | 0.03 to 0.83 |
| **Moving Toward Food** | `(1/snake_size) * 0.1` | +0.02 to +0.10 |
| **Moving Away** | `(-1/snake_size) * 0.1` | -0.02 to -0.10 |

---

## 🔄 How Gamma Works with Rewards

### Gamma Definition:
**File:** `main/train_cnn.py`, Line 84
```python
model = MaskablePPO(
    "CnnPolicy",
    env,
    ...
    gamma=0.94,  # ← Discount factor for future rewards
    ...
)
```

### What Gamma Does:

Gamma (γ) is the **discount factor** that determines how much the agent values future rewards vs immediate rewards.

#### Formula:
```
Total Return = R₀ + γR₁ + γ²R₂ + γ³R₃ + ... + γⁿRₙ
```

Where:
- `R₀` = immediate reward
- `R₁` = reward 1 step in future
- `R₂` = reward 2 steps in future
- `γ` = discount factor (gamma)

#### Example with Gamma = 0.94:

If the agent receives these rewards:
- Step 0: +1.0 (food eaten)
- Step 1: +0.1 (moving toward food)
- Step 2: +0.1 (moving toward food)
- Step 3: +1.0 (food eaten)

**Total discounted return:**
```
= 1.0 + (0.94 × 0.1) + (0.94² × 0.1) + (0.94³ × 1.0)
= 1.0 + 0.094 + 0.088 + 0.831
= 2.013
```

#### Gamma Values Impact:

| Gamma Value | Meaning | Use Case |
|-------------|---------|----------|
| **0.90** | Very short-term | Immediate actions matter most |
| **0.94** (current) | Short-term | Balance between immediate and future |
| **0.97** | Medium-term | More planning ahead |
| **0.99** | Long-term | Very forward-looking |
| **1.0** | No discount | All future rewards equally important |

---

## 🔗 How They Work Together

### Step-by-Step Process:

1. **Agent Takes Action** → `step(action)` is called
2. **Reward Function Calculates Immediate Reward** → Returns `reward` value
3. **PPO Collects Experience** → Stores (state, action, reward, next_state)
4. **Gamma Discounts Future Rewards** → Calculates discounted return:
   ```python
   # Inside PPO algorithm (simplified)
   discounted_return = reward + gamma * next_reward + gamma² * future_reward + ...
   ```
5. **Policy Update** → Agent learns to maximize discounted returns

### Visual Example:

```
Timeline:  Step 0    Step 1    Step 2    Step 3    Step 4
Reward:    +1.0      +0.1      +0.1      +1.0      -10.0 (death)

With gamma=0.94:
Return = 1.0 + 0.94×0.1 + 0.94²×0.1 + 0.94³×1.0 + 0.94⁴×(-10.0)
       = 1.0 + 0.094 + 0.088 + 0.831 + (-7.33)
       = -5.32 (negative because death penalty is large)

With gamma=0.99:
Return = 1.0 + 0.99×0.1 + 0.99²×0.1 + 0.99³×1.0 + 0.99⁴×(-10.0)
       = 1.0 + 0.099 + 0.098 + 0.970 + (-9.61)
       = -7.44 (more negative because future penalty weighs more)
```

---

## 📊 Where Gamma is Used in PPO

Gamma is used internally by Stable-Baselines3 in these calculations:

### 1. **Value Function Learning**
```python
# Estimates expected future rewards
value_target = reward + gamma * next_value
```

### 2. **Advantage Calculation**
```python
# Advantage = how much better this action is than expected
advantage = discounted_return - value_estimate
```

### 3. **Policy Gradient**
```python
# Policy learns to maximize discounted returns
policy_loss = -log_prob(action) * advantage
```

---

## 🛠️ How to Modify

### Change Reward Function:
**File:** `main/snake_game_custom_wrapper_cnn.py`, Lines 46-86

**Example - Increase Food Reward:**
```python
# Line 71: Change from
reward = info["snake_size"] / self.grid_size
# To:
reward = 1.0  # Fixed high reward for eating food
```

**Example - Add Survival Bonus:**
```python
# After line 81, add:
reward += 0.02  # Small bonus for surviving each step
```

### Change Gamma:
**File:** `main/train_cnn.py`, Line 84

**Example - More Long-term Thinking:**
```python
# Line 84: Change from
gamma=0.94,
# To:
gamma=0.97,  # Agent values future rewards more
```

---

## ⚠️ Important Notes

1. **Gamma and Reward Scale Must Match:**
   - If rewards are large (e.g., 100), gamma can be lower (0.9)
   - If rewards are small (e.g., 0.1), gamma should be higher (0.99)

2. **Current Reward Range:**
   - Max: ~14.1 (victory)
   - Min: ~-14.1 (early death)
   - Gamma 0.94 works well for this range

3. **Reward Shaping:**
   - More frequent rewards = faster learning
   - Sparse rewards (only at end) = slower learning
   - Current setup: rewards every step (good!)

4. **Gamma Too High:**
   - Agent may focus too much on distant future
   - Can lead to overly cautious behavior

5. **Gamma Too Low:**
   - Agent only cares about immediate rewards
   - May miss long-term strategies

---

## 🎯 Recommendations

### For Better Performance:

1. **Increase Food Reward:**
   ```python
   # In snake_game_custom_wrapper_cnn.py, line 71:
   reward = 1.0  # Instead of snake_size/grid_size
   ```

2. **Increase Gamma:**
   ```python
   # In train_cnn.py, line 84:
   gamma=0.97,  # More long-term planning
   ```

3. **Add Survival Bonus:**
   ```python
   # In snake_game_custom_wrapper_cnn.py, after line 81:
   reward += 0.02
   ```

---

## 📝 Summary

- **Reward Function:** `snake_game_custom_wrapper_cnn.py` → `step()` method (lines 46-86)
- **Gamma:** `train_cnn.py` → Line 84 in `MaskablePPO` initialization
- **Gamma discounts future rewards** when calculating total return
- **Current gamma=0.94** balances immediate and future rewards
- **Reward function** provides immediate feedback every step
- **Together** they guide the agent to maximize long-term success

