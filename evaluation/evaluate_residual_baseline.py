
import numpy as np

from environment.hev_env_residual import HEVResidualEnv


def main():
    env = HEVResidualEnv(
        target_soc=0.70,
        feedback_gain=5.0,
        residual_scale=0.20,
    )

    observation, _ = env.reset(seed=42)

    total_fuel_kwh = 0.0
    regen_energy_kwh = 0.0
    friction_energy_kwh = 0.0

    max_power_error = 0.0
    max_unmet = 0.0

    while True:

        # Zero residual means only the SOC-feedback controller acts.
        action = np.array([0.0], dtype=np.float32)

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        dt = (
            env.t[env.i] - env.t[env.i - 1]
            if env.i < len(env.t)
            else env.t[-1] - env.t[-2]
        )

        total_fuel_kwh = info["fuel_energy_kwh"]

        if (
            env.demand[env.i - 1] < 0
            and info["motor_power_kw"] < 0
        ):
            regen_energy_kwh += (
                abs(info["motor_power_kw"]) * dt / 3600.0
            )
        friction_energy_kwh += (
            info["friction_brake_kw"] * dt / 3600.0
        )

        max_power_error = max(
            max_power_error,
            abs(info["power_balance_error_kw"]),
        )

        max_unmet = max(
            max_unmet,
            info["unmet_propulsion_kw"],
        )

        if terminated or truncated:
            break

    print("\nRESIDUAL ENVIRONMENT — ZERO-CORRECTION BASELINE")
    print("------------------------------------------------")
    print(f"Initial SOC:          {env.initial_soc:.4%}")
    print(f"Final SOC:            {info['soc']:.4%}")
    print(f"Fuel energy:          {total_fuel_kwh:.4f} kWh")
    print(f"Regenerative energy:  {regen_energy_kwh:.4f} kWh")
    print(f"Friction brake energy:{friction_energy_kwh:.4f} kWh")
    print(f"Maximum temperature:  {env.b.temperature_c:.2f} °C")
    print(f"Maximum power error:  {max_power_error:.3e} kW")
    print(f"Maximum unmet power:  {max_unmet:.3e} kW")

    env.close()


if __name__ == "__main__":
    main()
