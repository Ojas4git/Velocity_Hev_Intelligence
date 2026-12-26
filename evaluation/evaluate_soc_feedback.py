
from environment.hev_env_relative import HEVRelativeEnv


def run_feedback_episode(K=10.0, target_soc=0.70):

    env = HEVRelativeEnv()
    observation, info = env.reset(seed=42)

    initial_soc = env.b.soc

    regen_mechanical_kwh = 0.0
    regen_battery_kwh = 0.0
    friction_energy_kwh = 0.0

    standstill_engine_steps = 0
    ceiling_steps = 0

    max_power_error = 0.0
    max_unmet = 0.0

    while True:

        i = env.i

        if i < len(env.t) - 1:
            dt = float(env.t[i + 1] - env.t[i])
        else:
            dt = float(env.t[i] - env.t[i - 1])

        demand = float(env.demand[i])

        # SOC-feedback control law.
        action_value = max(
            -1.0,
            min(1.0, K * (env.b.soc - target_soc))
        )

        action = [action_value]

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        motor_kw = info["motor_power_kw"]
        battery_kw = info["battery_power_kw"]
        engine_kw = info["engine_power_kw"]

        if demand < 0.0 and motor_kw < 0.0:
            regen_mechanical_kwh += (
                abs(motor_kw) * dt / 3600.0
            )

            regen_battery_kwh += (
                abs(battery_kw) * dt / 3600.0
            )

        friction_energy_kwh += (
            info["friction_brake_kw"] * dt / 3600.0
        )

        if abs(demand) <= 1e-6 and engine_kw > 1e-6:
            standstill_engine_steps += 1

        if info["soc"] >= 0.799:
            ceiling_steps += 1

        max_power_error = max(
            max_power_error,
            abs(info["power_balance_error_kw"])
        )

        max_unmet = max(
            max_unmet,
            abs(info["unmet_propulsion_kw"])
        )

        if terminated or truncated:
            break

    print("\n========== SOC FEEDBACK RESULTS ==========")
    print(f"K:                         {K}")
    print(f"Target SOC:                {target_soc * 100:.2f}%")
    print(f"Initial SOC:               {initial_soc * 100:.2f}%")
    print(f"Final SOC:                 {env.b.soc * 100:.2f}%")
    print(f"Fuel energy:               {env.fuel_energy_kwh:.4f} kWh")
    print(f"Regen mechanical energy:   {regen_mechanical_kwh:.4f} kWh")
    print(f"Regen battery energy:      {regen_battery_kwh:.4f} kWh")
    print(f"Friction braking energy:   {friction_energy_kwh:.4f} kWh")
    print(f"Standstill engine steps:   {standstill_engine_steps}")
    print(f"SOC ceiling steps:         {ceiling_steps}")
    print(f"Maximum temperature:       {env.b.temperature_c:.2f} °C")
    print(f"Maximum power error:       {max_power_error:.3e} kW")
    print(f"Maximum unmet propulsion:  {max_unmet:.3e} kW")
    print("==========================================")

    env.close()


if __name__ == "__main__":

    run_feedback_episode(K=10.0, target_soc=0.70)
    run_feedback_episode(K=10.0, target_soc=0.65)
