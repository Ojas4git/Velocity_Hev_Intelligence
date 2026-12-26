
from environment.hev_env_relative import HEVRelativeEnv


def run_neutral_episode():
    env = HEVRelativeEnv()

    observation, info = env.reset(seed=42)

    fuel_energy = 0.0
    regen_energy = 0.0
    friction_energy = 0.0
    battery_loss_energy = 0.0

    engine_standstill_steps = 0
    ceiling_steps = 0

    max_power_error = 0.0
    max_unmet_power = 0.0

    initial_soc = env.b.soc
    min_soc = initial_soc
    max_soc = initial_soc

    steps = 0

    while True:
        i = env.i

        if i < len(env.t) - 1:
            dt = float(env.t[i + 1] - env.t[i])
        else:
            dt = float(env.t[i] - env.t[i - 1])

        demand = float(env.demand[i])

        # Neutral action: engine follows wheel demand.
        action = [0.0]

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        engine_kw = info["engine_power_kw"]
        motor_kw = info["motor_power_kw"]
        battery_kw = info["battery_power_kw"]
        friction_kw = info["friction_brake_kw"]

        fuel_energy = info["fuel_energy_kwh"]

        if demand < 0.0 and motor_kw < 0.0:
            regen_energy += abs(motor_kw) * dt / 3600.0

        friction_energy += friction_kw * dt / 3600.0

        battery_loss_energy += (
            env.b.calculate_loss(battery_kw) * dt / 3600.0
        )

        if abs(demand) <= 1e-6 and engine_kw > 1e-6:
            engine_standstill_steps += 1

        if info["soc"] >= 0.799:
            ceiling_steps += 1

        min_soc = min(min_soc, info["soc"])
        max_soc = max(max_soc, info["soc"])

        max_power_error = max(
            max_power_error,
            abs(info["power_balance_error_kw"]),
        )

        max_unmet_power = max(
            max_unmet_power,
            abs(info["unmet_propulsion_kw"]),
        )

        steps += 1

        if terminated or truncated:
            break

    final_soc = env.b.soc

    print("\n========== RELATIVE ENVIRONMENT: NEUTRAL ACTION ==========")
    print(f"Simulation steps:             {steps}")
    print(f"Initial SOC:                  {initial_soc * 100:.2f}%")
    print(f"Final SOC:                    {final_soc * 100:.2f}%")
    print(f"Minimum SOC:                  {min_soc * 100:.2f}%")
    print(f"Maximum SOC:                  {max_soc * 100:.2f}%")
    print(f"Fuel energy:                  {fuel_energy:.4f} kWh")
    print(f"Braking regenerative energy:  {regen_energy:.4f} kWh")
    print(f"Friction braking energy:      {friction_energy:.4f} kWh")
    print(f"Battery loss energy:          {battery_loss_energy:.6f} kWh")
    print(f"Engine-on standstill steps:   {engine_standstill_steps}")
    print(f"Steps at SOC >= 79.9%:         {ceiling_steps}")
    print(f"Maximum power balance error:  {max_power_error:.3e} kW")
    print(f"Maximum unmet propulsion:     {max_unmet_power:.3e} kW")
    print(f"Maximum temperature:          {env.b.temperature_c:.2f} °C")
    print("==========================================================\n")

    env.close()


if __name__ == "__main__":
    run_neutral_episode()
