
import os

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from environment.hev_env import HEVEnv


def main():
    # Create and validate the environment.
    env = HEVEnv()
    check_env(env, warn=True)
    env = Monitor(env)

    # Use completely separate paths for the new reward design.
    checkpoint_dir = "results/checkpoints_reward_v2"
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=5000,
        save_path=checkpoint_dir,
        name_prefix="sac_reward_v2"
    )

    # Create a fresh SAC model.
    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=200_000,
        learning_starts=5000,
        batch_size=256,
        tau=0.005,
        gamma=0.9995,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        seed=42,
        device="auto",
        verbose=1
    )

    print("Starting fresh SAC training with the redesigned reward...")

    model.learn(
        total_timesteps=200_000,
        callback=checkpoint_callback,
        reset_num_timesteps=True
    )

    # Save the new model without touching previous models.
    model.save("results/sac_model_reward_v2")

    print("Training completed.")
    print("New model: results/sac_model_reward_v2.zip")


if __name__ == "__main__":
    main()
