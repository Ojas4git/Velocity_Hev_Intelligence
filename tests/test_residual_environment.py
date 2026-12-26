
import numpy as np
from gymnasium.utils.env_checker import check_env

from environment.hev_env_residual import HEVResidualEnv


def test_residual_environment_gymnasium_compatibility():
    env = HEVResidualEnv()
    check_env(env, skip_render_check=True)
    env.close()


def test_residual_environment_full_episode():
    env = HEVResidualEnv()

    observation, info = env.reset(seed=42)

    assert env.observation_space.contains(observation)

    total_reward = 0.0
    max_power_error = 0.0
    max_unmet_power = 0.0

    steps = 0

    while True:
        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        assert env.observation_space.contains(observation)
        assert np.isfinite(reward)

        max_power_error = max(
            max_power_error,
            abs(info["power_balance_error_kw"]),
        )

        max_unmet_power = max(
            max_unmet_power,
            info["unmet_propulsion_kw"],
        )

        total_reward += reward
        steps += 1

        if terminated or truncated:
            break

    assert steps == len(env.t)
    assert max_power_error < 1e-6
    assert max_unmet_power < 1e-6

    assert 0.40 <= info["soc"] <= 0.80
    assert info["fuel_energy_kwh"] >= 0.0

    print("\nResidual environment test results")
    print("--------------------------------")
    print(f"Steps: {steps}")
    print(f"Final SOC: {info['soc']:.4f}")
    print(f"Fuel energy: {info['fuel_energy_kwh']:.4f} kWh")
    print(f"Maximum power balance error: {max_power_error:.3e} kW")
    print(f"Maximum unmet propulsion: {max_unmet_power:.3e} kW")
    print(f"Total reward: {total_reward:.4f}")

    env.close()
