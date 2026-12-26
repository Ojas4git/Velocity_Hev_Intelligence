
import os
import numpy as np
import pandas as pd

from stable_baselines3 import SAC

from simulation.core import load_cycle
from models.vehicle import VehicleModel
from models.engine import EngineModel
from models.motor import MotorModel
from models.battery import BatteryModel

from controllers.rule_based_ems import RuleBasedEMS
from simulation.power_allocation import allocate_power
from environment.action_mapping import map_relative_engine_request


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

INITIAL_SOC_VALUES = [0.50, 0.60, 0.70, 0.80]

FEEDBACK_K = 5.0
TARGET_SOC = 0.70
RESIDUAL_SCALE = 0.20

V3_MODEL_PATH = "results/sac_model_reward_v3.zip"
RESIDUAL_MODEL_PATH = "results/sac_residual_model.zip"

OUTPUT_DIR = "results"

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
# OBSERVATION
# ---------------------------------------------------------

def make_observation(demand, speed, battery):

    return np.array(
        [
            np.clip(demand / 60.0, -2.0, 2.0),
            np.clip(speed / (140.0 / 3.6), 0.0, 1.0),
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


# ---------------------------------------------------------
# COMMON CONTROLLER SIMULATION
# ---------------------------------------------------------

def run_controller(
    name,
    controller_type,
    t,
    v,
    v3_model,
    residual_model,
    initial_soc,
):

    car = VehicleModel()
    engine = EngineModel()
    motor = MotorModel()

    # Initialize battery with the current experimental SOC.
    battery = BatteryModel(initial_soc=initial_soc)

    rule = RuleBasedEMS()

    speed = v / 3.6

    acceleration = car.calculate_acceleration(speed, t)

    forces = car.calculate_forces(speed, acceleration)

    wheel_power = forces[3]

    demand_array = car.wheel_power_kw(
        speed,
        wheel_power,
    )

    rows = []

    for i, demand in enumerate(demand_array):

        d = float(demand)

        if i < len(t) - 1:
            dt = float(t[i + 1] - t[i])
        else:
            dt = float(t[i] - t[i - 1])

        obs = make_observation(
            d,
            speed[i],
            battery,
        )

        # ---------------------------------------------
        # 1. RULE-BASED EMS
        # ---------------------------------------------

        if controller_type == "rule":

            engine_request, _ = rule.calculate_power_split(
                d,
                battery.soc,
            )

        # ---------------------------------------------
        # 2. ORIGINAL V3 SAC
        # ---------------------------------------------

        elif controller_type == "v3":

            action, _ = v3_model.predict(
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

            # Original V3 action interpretation.
            engine_request = (
                (action_value + 1.0) * 30.0
            )

        # ---------------------------------------------
        # 3. SOC FEEDBACK EMS
        # ---------------------------------------------

        elif controller_type == "feedback":

            action_value = float(
                np.clip(
                    FEEDBACK_K * (battery.soc - TARGET_SOC),
                    -1.0,
                    1.0,
                )
            )

            engine_request = map_relative_engine_request(
                action=[action_value],
                demand_kw=d,
                battery=battery,
                motor=motor,
                dt_s=dt,
            )

        # ---------------------------------------------
        # 4. RESIDUAL SAC
        # ---------------------------------------------

        elif controller_type == "residual":

            residual_action, _ = residual_model.predict(
                obs,
                deterministic=True,
            )

            residual_action = float(
                np.clip(
                    np.asarray(residual_action).reshape(-1)[0],
                    -1.0,
                    1.0,
                )
            )

            feedback_action = float(
                np.clip(
                    FEEDBACK_K * (battery.soc - TARGET_SOC),
                    -1.0,
                    1.0,
                )
            )

            final_action = float(
                np.clip(
                    feedback_action
                    + RESIDUAL_SCALE * residual_action,
                    -1.0,
                    1.0,
                )
            )

            engine_request = map_relative_engine_request(
                action=[final_action],
                demand_kw=d,
                battery=battery,
                motor=motor,
                dt_s=dt,
            )

        else:

            raise ValueError(
                f"Unknown controller: {controller_type}"
            )

        # ---------------------------------------------
        # COMMON POWER ALLOCATION
        # ---------------------------------------------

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
                "time_s": float(t[i]),
                "speed_kmh": float(v[i]),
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

    # ---------------------------------------------
    # ENERGY CALCULATIONS
    # ---------------------------------------------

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

    braking_mask = (
        df["wheel_demand_kw"].to_numpy() < 0
    )

    regen_mechanical = integrate_kwh(
        np.where(
            braking_mask,
            np.maximum(
                -df["motor_kw"].to_numpy(),
                0.0,
            ),
            0.0,
        ),
        time,
    )

    regen_battery = integrate_kwh(
        np.where(
            braking_mask,
            np.maximum(
                -df["battery_kw"].to_numpy(),
                0.0,
            ),
            0.0,
        ),
        time,
    )

    final_soc = float(df["soc"].iloc[-1])

    battery_energy = battery.nominal_energy_kwh

    # Approximate SOC-restoration fuel correction.
    # Uses the actual starting SOC of this experiment.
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

    standstill_steps = int(
        (
            (df["wheel_demand_kw"].abs() <= 1e-6)
            & (df["engine_kw"] > 1e-6)
        ).sum()
    )

    ceiling_steps = int(
        (df["soc"] >= 0.799).sum()
    )

    floor_steps = int(
        (df["soc"] <= 0.401).sum()
    )

    # ---------------------------------------------
    # SUMMARY
    # ---------------------------------------------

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
        "soc_floor_steps": floor_steps,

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

    # ---------------------------------------------
    # SAVE UNIQUE TIME-SERIES FILE
    # ---------------------------------------------

    safe_name = name.lower().replace(" ", "_")
    soc_label = int(round(initial_soc * 100))

    timeseries_file = os.path.join(
        OUTPUT_DIR,
        f"robustness_soc_{soc_label}_{safe_name}_timeseries.csv",
    )

    df.to_csv(
        timeseries_file,
        index=False,
    )

    return summary


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Verify model availability.
    for path in [V3_MODEL_PATH, RESIDUAL_MODEL_PATH]:

        if not os.path.exists(path):

            raise FileNotFoundError(
                f"Required model not found: {path}"
            )

    print("Loading WLTC Class 3b cycle...")

    t, v = load_cycle(
        "data/wltc_class3b.csv"
    )

    print("Loading existing SAC models...")

    v3_model = SAC.load(V3_MODEL_PATH)

    residual_model = SAC.load(
        RESIDUAL_MODEL_PATH
    )

    controllers = [
        ("Rule-Based EMS", "rule"),
        ("Original V3 SAC", "v3"),
        ("SOC Feedback K5", "feedback"),
        ("Residual SAC", "residual"),
    ]

    all_results = []

    # ---------------------------------------------
    # LOOP THROUGH INITIAL SOC VALUES
    # ---------------------------------------------

    for initial_soc in INITIAL_SOC_VALUES:

        print("\n" + "=" * 65)

        print(
            f"TESTING INITIAL SOC: {initial_soc * 100:.0f}%"
        )

        print("=" * 65)

        for name, controller_type in controllers:

            print(f"\nEvaluating: {name}")

            summary = run_controller(
                name=name,
                controller_type=controller_type,
                t=t,
                v=v,
                v3_model=v3_model,
                residual_model=residual_model,
                initial_soc=initial_soc,
            )

            all_results.append(summary)

            print(
                f"Initial SOC: {initial_soc * 100:.1f}% | "
                f"Final SOC: {summary['final_soc'] * 100:.2f}% | "
                f"Minimum SOC: {summary['min_soc'] * 100:.2f}% | "
                f"Fuel: {summary['fuel_energy_kwh']:.4f} kWh | "
                f"Equivalent fuel estimate: "
                f"{summary['equivalent_fuel_estimate_kwh']:.4f} kWh"
            )

    # ---------------------------------------------
    # SAVE COMBINED RESULTS
    # ---------------------------------------------

    comparison = pd.DataFrame(all_results)

    output_file = os.path.join(
        OUTPUT_DIR,
        "initial_soc_robustness_results.csv",
    )

    comparison.to_csv(
        output_file,
        index=False,
    )

    display_columns = [

        "initial_soc",
        "controller",
        "final_soc",
        "min_soc",
        "fuel_energy_kwh",
        "equivalent_fuel_estimate_kwh",
        "regen_mechanical_kwh",
        "friction_braking_kwh",
        "battery_loss_kwh",
        "max_temperature_c",
        "final_soh",
        "max_unmet_propulsion_kw",
        "max_power_balance_error_kw",
    ]

    print(
        "\n========== INITIAL SOC ROBUSTNESS RESULTS ==========\n"
    )

    print(
        comparison[display_columns].to_string(
            index=False
        )
    )

    print("\nResults saved:")
    print(output_file)

    print(
        "\nIndividual time-series files saved with separate SOC labels."
    )

    print(
        "\nExisting trained models and previous comparison results were not modified."
    )


if __name__ == "__main__":
    main()
