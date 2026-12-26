
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from environment.hev_env_residual import HEVResidualEnv


def main():

    total_timesteps = 200_000

    model_path = Path("results/sac_residual_model.zip")
    checkpoint_dir = Path("results/checkpoints_residual")

    # Protect existing experimental results.
    if model_path.exists():
        raise FileExistsError(
            f"{model_path} already exists. "
            "Choose a new output filename before training."
        )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(parents=True, exist_ok=True)

    env = HEVResidualEnv(
        target_soc=0.70,
        feedback_gain=5.0,
        residual_scale=0.20,
    )

    env = Monitor(env)

    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        buffer_size=200_000,
        learning_starts=5_000,
        batch_size=256,
        tau=0.005,
        gamma=0.9995,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        seed=42,
        verbose=1,
        tensorboard_log="results/tensorboard_residual/",
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path=str(checkpoint_dir),
        name_prefix="sac_residual",
    )

    print("\nStarting Residual SAC training...")
    print(f"Target SOC: 70%")
    print(f"Feedback gain: 5.0")
    print(f"Residual scale: 0.20")
    print(f"Training timesteps: {total_timesteps}")

    model.learn(
        total_timesteps=total_timesteps,
        callback=checkpoint_callback,
        progress_bar=True,
    )

    model.save(str(model_path))

    print("\nTraining completed.")
    print(f"Final model saved to: {model_path}")

    env.close()


if __name__ == "__main__":
    main()
