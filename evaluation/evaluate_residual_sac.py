
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import SAC

from environment.hev_env_residual import HEVResidualEnv


def main():

    model_path = Path("results/sac_residual_model.zip")

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    env = HEVResidualEnv(
        target_soc=0.70,
        feedback_gain=5.0,
        residual_scale=0.20,
    )

    model = SAC.load(str(model_path))

    observation, _ = env.reset(seed=42)

    records = []

    fuel_energy_kwh = 0.0
    regen_mechanical_kwh = 0.0
    regen_battery_kwh = 0.0
    friction_energy_kwh = 0.0
    engine_mechanical_kwh = 0.0

    max_temperature = env.b.temperature_c
    min_soh = env.b.soh

    max_power_error = 0.0
    max_unmet = 0.0
    engine_standstill_steps = 0

    while True:

        i = env.i

        dt = (
            env.t[i + 1] - env.t[i]
            if i < len(env.t) - 1
            else env.t[i] - env.t[i - 1]
        )

        action, _ = model.predict(
            observation,
            deterministic=True,
        )

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        demand = float(env.demand[i])
        engine_kw = info["engine_power_kw"]
        motor_kw = info["motor_power_kw"]
        battery_kw = info["battery_power_kw"]
        friction_kw = info["friction_brake_kw"]

        fuel_step = (
            env.e.fuel_power_kw(engine_kw) * dt / 3600.0
        )

        fuel_energy_kwh += fuel_step

        engine_mechanical_kwh += (
            engine_kw * dt / 3600.0
        )

        # Count regeneration only during vehicle braking.
        if demand < 0 and motor_kw < 0:

            regen_mechanical_kwh += (
                abs(motor_kw) * dt / 3600.0
            )

            regen_battery_kwh += (
                abs(battery_kw) * dt / 3600.0
            )

        friction_energy_kwh += (
            friction_kw * dt / 3600.0
        )

        max_temperature = max(
            max_temperature,
            info["temperature_c"],
        )

        min_soh = min(min_soh, info["soh_proxy"])

        max_power_error = max(
            max_power_error,
            abs(info["power_balance_error_kw"]),
        )

        max_unmet = max(
            max_unmet,
            info["unmet_propulsion_kw"],
        )

        if abs(demand) < 1e-6 and engine_kw > 1e-6:
            engine_standstill_steps += 1

        records.append({
            "time_s": float(env.t[i]),
            "speed_kmh": float(env.v[i]),
            "wheel_demand_kw": demand,
            "sac_residual_action": float(
                info["residual_action"]
            ),
            "feedback_action": float(
                info["feedback_action"]
            ),
            "final_action": float(info["final_action"]),
            "engine_request_kw": float(
                info["engine_request_kw"]
            ),
            "engine_kw": engine_kw,
            "motor_kw": motor_kw,
            "battery_kw": battery_kw,
            "friction_brake_kw": friction_kw,
            "fuel_input_kw": float(
                env.e.fuel_power_kw(engine_kw)
            ),
            "soc": float(info["soc"]),
            "temperature_c": float(
                info["temperature_c"]
            ),
            "soh_proxy": float(info["soh_proxy"]),
            "unmet_propulsion_kw": float(
                info["unmet_propulsion_kw"]
            ),
            "power_balance_error_kw": float(
                info["power_balance_error_kw"]
            ),
        })

        if terminated or truncated:
            break

    results = pd.DataFrame(records)

    output_path = Path(
        "results/residual_sac_timeseries.csv"
    )

    results.to_csv(output_path, index=False)

    print("\nRESIDUAL SAC — FULL WLTC EVALUATION")
    print("----------------------------------------")
    print(f"Timesteps: {len(results)}")
    print(f"Initial SOC: {env.initial_soc:.4%}")
    print(f"Final SOC: {info['soc']:.4%}")
    print(f"Minimum SOC: {results['soc'].min():.4%}")
    print(f"Maximum SOC: {results['soc'].max():.4%}")
    print(f"Fuel energy: {fuel_energy_kwh:.4f} kWh")
    print(
        f"Engine mechanical energy: "
        f"{engine_mechanical_kwh:.4f} kWh"
    )
    print(
        f"Regenerative mechanical energy: "
        f"{regen_mechanical_kwh:.4f} kWh"
    )
    print(
        f"Regenerative battery energy: "
        f"{regen_battery_kwh:.4f} kWh"
    )
    print(
        f"Friction braking energy: "
        f"{friction_energy_kwh:.4f} kWh"
    )
    print(f"Maximum temperature: {max_temperature:.2f} °C")
    print(f"Minimum SOH proxy: {min_soh:.6f}")
    print(
        f"Engine-on standstill steps: "
        f"{engine_standstill_steps}"
    )
    print(
        f"Maximum power balance error: "
        f"{max_power_error:.3e} kW"
    )
    print(
        f"Maximum unmet propulsion: "
        f"{max_unmet:.3e} kW"
    )

    print(f"\nTimeseries saved to: {output_path}")

    env.close()


if __name__ == "__main__":
    main()
