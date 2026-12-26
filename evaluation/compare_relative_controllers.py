
import os
import numpy as np
import pandas as pd

from stable_baselines3 import SAC

from simulation.core import load_cycle, simulate
from simulation.power_allocation import allocate_power

from models.vehicle import VehicleModel
from models.engine import EngineModel
from models.motor import MotorModel
from models.battery import BatteryModel

from controllers.rule_based_ems import RuleBasedEMS

from environment.action_mapping import map_relative_engine_request


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

INITIAL_SOC = 0.70
FEEDBACK_K = 10.0

V3_MODEL_PATH = "results/sac_model_reward_v3.zip"

OUTPUT_DIR = "results"

# Illustrative equivalent-fuel correction assumptions.
ENGINE_EFFICIENCY = 0.32
CHARGING_EFFICIENCY = 0.70


# ---------------------------------------------------------
# COMMON ENERGY INTEGRATION
# ---------------------------------------------------------

def integrate_kwh(values, time_s):
    return float(
        np.trapezoid(
            np.asarray(values, dtype=float),
            np.asarray(time_s, dtype=float),
        ) / 3600.0
    )


# ---------------------------------------------------------
# COMMON SIMULATION
# ---------------------------------------------------------

def run_controller(name, t, v, controller, sac_model=None):

    car = VehicleModel()
    engine = EngineModel()
    motor = MotorModel()
    battery = BatteryModel(initial_soc=INITIAL_SOC)

    rule = RuleBasedEMS()

    speed = v / 3.6

    acceleration = car.calculate_acceleration(speed, t)

    _, _, _, wheel_power = car.calculate_forces(
        speed,
        acceleration,
    )

    demand_array = car.wheel_power_kw(
        speed,
        car.calculate_forces(speed, acceleration)[3],
    )

    # Store simulation results.
    rows = []

    for i, demand in enumerate(demand_array):

        d = float(demand)

        if i < len(t) - 1:
            dt = float(t[i + 1] - t[i])
        else:
            dt = float(t[i] - t[i - 1])

        # Construct the same observation used by the original
        # environment and the original simulation.
        obs = np.array(
            [
                np.clip(d / 60.0, -2.0, 2.0),
                np.clip(speed[i] / (140.0 / 3.6), 0.0, 1.0),
                battery.soc,
                np.clip(
                    (battery.temperature_c - 25.0) / 30.0,
                    -2.0,
                    4.0,
                ),
                battery.soh,
            ],
            dtype=np.float32,
        )

        # -------------------------------------------------
        # CONTROLLER 1: ORIGINAL RULE-BASED EMS
        # -------------------------------------------------

        if controller == "rule":

            engine_request, _ = rule.calculate_power_split(
                d,
                battery.soc,
            )

        # -------------------------------------------------
        # CONTROLLER 2: ORIGINAL V3 SAC
        # -------------------------------------------------

        elif controller == "v3":

            action, _ = sac_model.predict(
                obs,
                deterministic=True,
            )

            action_value = float(
                np.clip(
                    np.asarray(action).reshape(-1)[0],
                    -1.0,
                    1.0,
                )
            )

            # Preserve the original V3 action interpretation.
            engine_request = (action_value + 1.0) * 30.0

        # -------------------------------------------------
        # CONTROLLERS 3, 4 AND 5: RELATIVE ACTION
        # -------------------------------------------------

        elif controller == "neutral":

            action_value = 0.0

            engine_request = map_relative_engine_request(
                action=[action_value],
                demand_kw=d,
                battery=battery,
                motor=motor,
                dt_s=dt,
            )

        elif controller == "feedback_70":

            action_value = np.clip(
                FEEDBACK_K * (battery.soc - 0.70),
                -1.0,
                1.0,
            )

            engine_request = map_relative_engine_request(
                action=[action_value],
                demand_kw=d,
                battery=battery,
                motor=motor,
                dt_s=dt,
            )

        elif controller == "feedback_65":

            action_value = np.clip(
                FEEDBACK_K * (battery.soc - 0.65),
                -1.0,
                1.0,
            )

            engine_request = map_relative_engine_request(
                action=[action_value],
                demand_kw=d,
                battery=battery,
                motor=motor,
                dt_s=dt,
            )

        else:
            raise ValueError(f"Unknown controller: {controller}")

        # -------------------------------------------------
        # COMMON POWER ALLOCATION
        # -------------------------------------------------

        allocation = allocate_power(
            demand_kw=d,
            engine_request_kw=engine_request,
            engine=engine,
            motor=motor,
            battery=battery,
            dt_s=dt,
        )

        engine_kw = allocation["engine_kw"]
        motor_kw = allocation["motor_kw"]

        friction_kw = allocation["friction_brake_kw"]

        battery_kw = motor.battery_power_kw(motor_kw)

        battery_state = battery.update(
            battery_kw,
            dt,
        )

        fuel_input_kw = engine.fuel_power_kw(
            engine_kw
        )

        rows.append(
            {
                "time_s": t[i],
                "speed_kmh": v[i],
                "wheel_demand_kw": d,
                "engine_request_kw": engine_request,
                "engine_kw": engine_kw,
                "motor_kw": motor_kw,
                "battery_kw": battery_kw,
                "fuel_input_kw": fuel_input_kw,
                "battery_loss_kw": battery_state["loss_kw"],
                "soc": battery_state["soc"],
                "temperature_c": battery_state["temperature_c"],
                "soh_proxy": battery_state["soh"],
                "friction_brake_kw": friction_kw,
                "unmet_propulsion_kw": allocation[
                    "unmet_propulsion_kw"
                ],
                "power_balance_error_kw": allocation[
                    "power_error_kw"
                ],
            }
        )

    df = pd.DataFrame(rows)

    # -----------------------------------------------------
    # CONSISTENT ENERGY CALCULATIONS
    # -----------------------------------------------------

    time = df["time_s"].to_numpy()

    fuel_energy = integrate_kwh(
        df["fuel_input_kw"],
        time,
    )

    battery_loss = integrate_kwh(
        df["battery_loss_kw"],
        time,
    )

    friction_energy = integrate_kwh(
        df["friction_brake_kw"],
        time,
    )

    # Regeneration during braking only.
    braking_mask = df["wheel_demand_kw"].to_numpy() < 0

    regen_mechanical = integrate_kwh(
        np.where(
            braking_mask,
            np.maximum(-df["motor_kw"].to_numpy(), 0.0),
            0.0,
        ),
        time,
    )

    regen_battery = integrate_kwh(
        np.where(
            braking_mask,
            np.maximum(-df["battery_kw"].to_numpy(), 0.0),
            0.0,
        ),
        time,
    )

    initial_soc = INITIAL_SOC
    final_soc = float(df["soc"].iloc[-1])

    battery_energy = battery.nominal_energy_kwh

    # Approximate fuel equivalent for restoring the
    # difference between initial and final battery SOC.
    soc_energy_difference = (
        initial_soc - final_soc
    ) * battery_energy

    soc_fuel_correction = (
        soc_energy_difference
        / (ENGINE_EFFICIENCY * CHARGING_EFFICIENCY)
    )

    equivalent_fuel = (
        fuel_energy + soc_fuel_correction
    )

    # -----------------------------------------------------
    # OTHER DIAGNOSTICS
    # -----------------------------------------------------

    standstill_steps = int(
        (
            (df["wheel_demand_kw"].abs() <= 1e-6)
            & (df["engine_kw"] > 1e-6)
        ).sum()
    )

    ceiling_steps = int(
        (df["soc"] >= 0.799).sum()
    )

    summary = {
        "controller": name,
        "initial_soc": initial_soc,
        "final_soc": final_soc,
        "min_soc": float(df["soc"].min()),
        "max_soc": float(df["soc"].max()),
        "fuel_energy_kwh": fuel_energy,
        "soc_fuel_correction_kwh": soc_fuel_correction,
        "equivalent_fuel_estimate_kwh": equivalent_fuel,
        "battery_loss_kwh": battery_loss,
        "regen_mechanical_kwh": regen_mechanical,
        "regen_battery_kwh": regen_battery,
        "friction_braking_kwh": friction_energy,
        "engine_standstill_steps": standstill_steps,
        "soc_ceiling_steps": ceiling_steps,
        "max_temperature_c": float(
            df["temperature_c"].max()
        ),
        "final_soh": float(
            df["soh_proxy"].iloc[-1]
        ),
        "max_unmet_propulsion_kw": float(
            df["unmet_propulsion_kw"].abs().max()
        ),
        "max_power_balance_error_kw": float(
            df["power_balance_error_kw"].abs().max()
        ),
        "max_friction_brake_kw": float(
            df["friction_brake_kw"].max()
        ),
    }

    # Save to unique filenames. Existing results are untouched.
    safe_name = name.lower().replace(" ", "_")

    df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"relative_benchmark_{safe_name}_timeseries.csv",
        ),
        index=False,
    )

    return summary


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(V3_MODEL_PATH):
        raise FileNotFoundError(
            f"V3 checkpoint not found: {V3_MODEL_PATH}"
        )

    print("Loading WLTC cycle...")

    t, v = load_cycle(
        "data/wltc_class3b.csv"
    )

    # Confirm wheel-demand data is obtained from the
    # original simulation implementation.
    reference, _ = simulate(
        t,
        v,
        mode="rule",
        initial_soc=INITIAL_SOC,
    )

    print("Loading original V3 SAC checkpoint...")

    sac_model = SAC.load(
        V3_MODEL_PATH
    )

    controllers = [
        ("Rule-Based EMS", "rule"),
        ("Original V3 SAC", "v3"),
        ("Relative Neutral", "neutral"),
        ("SOC Feedback 70", "feedback_70"),
        ("SOC Feedback 65", "feedback_65"),
    ]

    results = []

    for name, controller_type in controllers:

        print(f"\nEvaluating: {name}")

        summary = run_controller(
            name=name,
            t=t,
            v=v,
            controller=controller_type,
            sac_model=sac_model,
        )

        results.append(summary)

        print(
            f"Fuel: {summary['fuel_energy_kwh']:.4f} kWh | "
            f"Final SOC: {summary['final_soc'] * 100:.2f}% | "
            f"Equivalent fuel estimate: "
            f"{summary['equivalent_fuel_estimate_kwh']:.4f} kWh"
        )

    comparison = pd.DataFrame(results)

    output_file = os.path.join(
        OUTPUT_DIR,
        "relative_controller_benchmark.csv",
    )

    comparison.to_csv(
        output_file,
        index=False,
    )

    print("\n========== FIVE-CONTROLLER BENCHMARK ==========\n")

    display_columns = [
        "controller",
        "final_soc",
        "fuel_energy_kwh",
        "equivalent_fuel_estimate_kwh",
        "regen_mechanical_kwh",
        "friction_braking_kwh",
        "battery_loss_kwh",
        "max_temperature_c",
        "max_unmet_propulsion_kw",
        "max_power_balance_error_kw",
    ]

    print(
        comparison[display_columns].to_string(
            index=False
        )
    )

    print("\nNew benchmark files saved in results/:")
    print("relative_controller_benchmark.csv")
    print("relative_benchmark_*_timeseries.csv")

    print("\nOriginal models and result files were not overwritten.")


if __name__ == "__main__":
    main()
