import os
import sys
import random

# Fix for Windows multiprocessing - must be before any torch imports
if sys.platform == "win32":
    import multiprocessing
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Already set

import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.callbacks import BaseCallback

import numpy as np

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from snake_game_custom_wrapper_cnn import SnakeEnv

experiment_name = "v2"

if torch.backends.mps.is_available():
    NUM_ENV = 32 * 2
elif sys.platform == "win32":
    NUM_ENV = 8  # Fewer processes on Windows to avoid multiprocessing issues
else:
    NUM_ENV = 32
LOG_DIR = f"logs/PPO_CNN_{experiment_name}"

os.makedirs(LOG_DIR, exist_ok=True)
class SnakeMetricsCallback(BaseCallback):
    """
    TensorBoard記錄性能
    """
    def __init__(self, verbose=0):
        super(SnakeMetricsCallback, self).__init__(verbose)

        self.episode_game_scores = []
        self.episode_wins = []
        self.episode_count = 0
        
    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self.episode_count += 1
                
                if self.episode_count <= 5:
                    print(f"\n=== Episode {self.episode_count} ===")
                    print(f"Info keys: {list(info.keys())}")
                    if "game_score" in info:
                        print(f"  game_score: {info['game_score']}")
                    if "is_win" in info:
                        print(f"  is_win: {info['is_win']}")
                
                if "game_score" in info:
                    self.episode_game_scores.append(info["game_score"])
                if "is_win" in info:
                    self.episode_wins.append(1 if info["is_win"] else 0)
        return True
    
    def _on_rollout_end(self) -> None:
        if self.episode_game_scores:
            self.logger.record("game_metrics/mean_game_score", np.mean(self.episode_game_scores))
            self.logger.record("game_metrics/max_game_score", np.max(self.episode_game_scores))
            self.logger.record("game_metrics/min_game_score", np.min(self.episode_game_scores))
            
            self.episode_game_scores = []
        
        if self.episode_wins:
            self.logger.record("game_metrics/win_rate", np.mean(self.episode_wins) * 100)
            self.logger.record("game_metrics/total_wins", np.sum(self.episode_wins))
            self.episode_wins = []

class CustomCheckpointCallback(BaseCallback):
    """
    Custom checkpoint callback that works correctly when resuming from a checkpoint.
    Saves checkpoints every checkpoint_interval steps from the starting timestep.
    """
    def __init__(self, save_freq: int, save_path: str, name_prefix: str = "ppo_snake", 
                 start_timestep: int = 0, verbose: int = 0):
        super(CustomCheckpointCallback, self).__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix
        self.start_timestep = start_timestep
        self.last_save = start_timestep
        
    def _on_step(self) -> bool:
        if self.n_calls > 0:
            # Calculate how many intervals have passed since start
            steps_since_start = self.num_timesteps - self.start_timestep
            if steps_since_start >= self.save_freq:
                intervals_passed = int(steps_since_start // self.save_freq)
                next_checkpoint_step = self.start_timestep + (intervals_passed * self.save_freq)
                
                # Save if we've reached or passed a checkpoint boundary we haven't saved yet
                if next_checkpoint_step > self.last_save:
                    path = os.path.join(self.save_path, f"{self.name_prefix}_{next_checkpoint_step}_steps")
                    self.model.save(path)
                    if self.verbose > 0:
                        print(f"Saved checkpoint to {path} (timestep: {self.num_timesteps})")
                    self.last_save = next_checkpoint_step
        return True

# Linear scheduler
def linear_schedule(initial_value, final_value=0.0):

    if isinstance(initial_value, str):
        initial_value = float(initial_value)
        final_value = float(final_value)
        assert (initial_value > 0.0)

    def scheduler(progress):
        return final_value + progress * (initial_value - final_value)

    return scheduler

def make_env(seed=0):
    def _init():
        env = SnakeEnv(seed=seed)
        env = ActionMasker(env, SnakeEnv.get_action_mask)
        env = Monitor(env)
        # Seed is already set in SnakeEnv constructor, no need to call env.seed()
        return env
    return _init

def main():

    # Generate a list of random seeds for each environment.
    seed_set = set()
    while len(seed_set) < NUM_ENV:
        seed_set.add(random.randint(0, int(1e9)))

    # Create the Snake environment.
    env = SubprocVecEnv([make_env(seed=s) for s in seed_set])

    if torch.backends.mps.is_available():
        lr_schedule = linear_schedule(5e-4, 2.5e-6)
        clip_range_schedule = linear_schedule(0.150, 0.025)
        # Instantiate a PPO agent using MPS (Metal Performance Shaders).
        model = MaskablePPO(
            "CnnPolicy",
            env,
            device="mps",
            verbose=1,
            n_steps=2048,
            batch_size=512*8,
            n_epochs=4,
            gamma=0.94,
            learning_rate=lr_schedule,
            clip_range=clip_range_schedule,
            tensorboard_log=LOG_DIR
        )
    else:
        lr_schedule = linear_schedule(2.5e-4, 2.5e-6)
        clip_range_schedule = linear_schedule(0.150, 0.025)
        # Instantiate a PPO agent using CUDA.
        model = MaskablePPO(
            "CnnPolicy",
            env,
            device="cuda",
            verbose=1,
            n_steps=2048,
            batch_size=1024,
            n_epochs=4,
            gamma=0.94,
            learning_rate=lr_schedule,
            clip_range=clip_range_schedule,
            tensorboard_log=LOG_DIR
        )

    RESUME_FROM_CHECKPOINT = True  # 從 checkpoint 繼續
    CHECKPOINT_PATH = "trained_models_cnn_v2/ppo_snake_29998080_steps.zip"  # Using previous checkpoint (latest one has ZIP corruption)
    start_timestep = 0  # Will be set after loading checkpoint
    
    # Set your desired total timesteps here (absolute total, not additional)
    DESIRED_TOTAL_TIMESTEPS = 50000000

    if RESUME_FROM_CHECKPOINT:
        print(f"Loading checkpoint from {CHECKPOINT_PATH}")
        model = MaskablePPO.load(
            CHECKPOINT_PATH,
            env=env,
            device="cuda",
            tensorboard_log=LOG_DIR
        )
        model.batch_size = 1024
        model.n_steps = 2048
        start_timestep = model.num_timesteps
        print(f"Checkpoint loaded successfully! Starting from {start_timestep} timesteps")
        
        # Calculate remaining timesteps needed
        remaining_timesteps = DESIRED_TOTAL_TIMESTEPS - start_timestep
        if remaining_timesteps <= 0:
            print(f"Warning: Model already has {start_timestep} timesteps, which exceeds desired total of {DESIRED_TOTAL_TIMESTEPS}")
            print("Training will stop immediately. Increase DESIRED_TOTAL_TIMESTEPS if you want to continue training.")
        else:
            print(f"Will train for {remaining_timesteps:,} more timesteps to reach {DESIRED_TOTAL_TIMESTEPS:,} total")

    # Set the save directory
    if torch.backends.mps.is_available():
        save_dir = f"trained_models_cnn_mps_{experiment_name}"
    else:
        save_dir = f"trained_models_cnn_{experiment_name}"
    os.makedirs(save_dir, exist_ok=True)

    checkpoint_interval = 500000  # Save checkpoint every 500,000 total steps
    # Use custom callback that works correctly when resuming from checkpoint
    checkpoint_callback = CustomCheckpointCallback(
        save_freq=checkpoint_interval, 
        save_path=save_dir, 
        name_prefix="ppo_snake",
        start_timestep=start_timestep,
        verbose=1
    )

    # Writing the training logs from stdout to a file
    original_stdout = sys.stdout
    log_file_path = os.path.join(save_dir, "training_log.txt")
    with open(log_file_path, 'w') as log_file:
        sys.stdout = log_file

        metrics_callback = SnakeMetricsCallback()

        model.learn(
            total_timesteps=DESIRED_TOTAL_TIMESTEPS,
            callback=[checkpoint_callback, metrics_callback],
            reset_num_timesteps=False  # Continue from checkpoint's timestep
        )
        env.close()

    # Restore stdout
    sys.stdout = original_stdout

    # Save the final model
    model.save(os.path.join(save_dir, "ppo_snake_final.zip"))

if __name__ == "__main__":
    main()
