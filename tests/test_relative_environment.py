
from stable_baselines3.common.env_checker import check_env

from environment.hev_env_relative import HEVRelativeEnv


def test_relative_environment_gymnasium():
    env = HEVRelativeEnv()

    check_env(env, warn=True)

    observation, info = env.reset(seed=42)

    assert env.observation_space.contains(observation)

    for _ in range(100):
        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        assert env.observation_space.contains(observation)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

        if terminated or truncated:
            break

    env.close()
