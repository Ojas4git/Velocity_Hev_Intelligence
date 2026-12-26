
import os
import numpy as np
import pandas as pd

from models.vehicle import VehicleModel
from models.engine import EngineModel
from models.motor import MotorModel
from models.battery import BatteryModel

from simulation.core import load_cycle
from simulation.power_allocation import allocate_power
from environment.action_mapping import map_relative_engine_request


# -------------------------------------------------
# EXPERIMENT CONFIGURATION
# -------------------------------------------------

INITIAL_SOC = 0.70

K_VALUES = [5.0, 10.0, 15.0, 20.0]

TARGET_SOC_VALUES = [0.65, 0.70, 0.75]

ENGINE_EFFICIENCY = 0.32
CHARGING_EFFICIENCY = 0.70

OUTPUT_FILE = (
    "results/soc_feedback_sensitivity.csv"
)


# -------------------------------------------------
# ENERGY INTEGRATION
# -------------------------------------------------

def integrate_kwh(values, time_s):

    return float(
        np.trapezoid(
            np.asarray(values, dtype=float),
            np.asarray(time_s, dtype=float),
        ) / 3600.0
    )


# -------------------------------------------------
# RUN ONE FEEDBACK SIMULATION
# -------------------------------------------------

def run_feedback_simulation(t, v, K, target_soc):

    car = VehicleModel()
    engine = EngineModel()
    motor = MotorModel()

    battery = BatteryModel(
        initial_soc=INITIAL_SOC
    )

    speed = v / 3.6

    acceleration = car.calculate_acceleration(
        speed,
        t,
    )

    _, _, _, force = car.calculate_forces(
        speed,
        acceleration,
    )

    wheel_demand = car.wheel_power_kw(
        speed,
        force,
    )

    rows = []

    for i, demand in enumerate(wheel_demand):

        d = float(demand)

        if i < len(t) - 1:
            dt = float(t[i + 1] - t[i])
        else:
            dt = float(t[i] - t[i - 1])

        # SOC feedback controller.
        action_value = np.clip(
            K * (battery.soc - target_soc),
            -1.0,
            1.0,
        )

        # Convert feedback action into engine request.
        engine_request = map_relative_engine_request(
            action=[action_value],
            demand_kw=d,
            battery=battery,
            motor=motor,
            dt_s=dt,
        )

        # Shared power allocation.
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

        battery_kw = motor.battery_power_kw(
            motor_kw
        )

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
                "wheel_demand_kw": d,
                "engine_kw": engine_kw,
                "motor_kw": motor_kw,
                "battery_kw": battery_kw,
                "fuel_input_kw": fuel_input_kw,
                "battery_loss_kw": battery_state["loss_kw"],
                "soc": battery_state["soc"],
                "temperature_c": battery_state["temperature_c"],
                "soh_proxy": battery_state["soh"],
                "friction_brake_kw": allocation[
                    "friction_brake_kw"
                ],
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
    # ENERGY METRICS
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

    final_soc = float(df["soc"].iloc[-1])

    # Approximate equivalent-fuel correction.
    soc_energy_difference = (
        INITIAL_SOC - final_soc
    ) * battery.nominal_energy_kwh

    soc_fuel_correction = (
        soc_energy_difference
        / (ENGINE_EFFICIENCY * CHARGING_EFFICIENCY)
    )

    equivalent_fuel = (
        fuel_energy + soc_fuel_correction
    )

    # ---------------------------------------------
    # OPERATING DIAGNOSTICS
    # ---------------------------------------------

    standstill_steps = int(
        (
            (df["wheel_demand_kw"].abs() <= 1e-6)
            & (df["engine_kw"] > 1e-6)
        ).sum()
    )

    ceiling_steps = int(
        (df["soc"] >= 0.799).sum()
    )

    return {
        "K": K,
        "target_soc": target_soc,
        "initial_soc": INITIAL_SOC,
        "final_soc": final_soc,
        "min_soc": float(df["soc"].min()),
        "max_soc": float(df["soc"].max()),
        "fuel_energy_kwh": fuel_energy,
        "soc_fuel_correction_kwh": soc_fuel_correction,
        "equivalent_fuel_estimate_kwh": equivalent_fuel,
        "regen_mechanical_kwh": regen_mechanical,
        "regen_battery_kwh": regen_battery,
        "friction_braking_kwh": friction_energy,
        "battery_loss_kwh": battery_loss,
        "max_temperature_c": float(
            df["temperature_c"].max()
        ),
        "final_soh": float(
            df["soh_proxy"].iloc[-1]
        ),
        "standstill_engine_steps": standstill_steps,
        "soc_ceiling_steps": ceiling_steps,
        "max_unmet_propulsion_kw": float(
            df["unmet_propulsion_kw"].abs().max()
        ),
        "max_power_balance_error_kw": float(
            df["power_balance_error_kw"].abs().max()
        ),
    }


# -------------------------------------------------
# MAIN EXPERIMENT
# -------------------------------------------------

def main():

    os.makedirs("results", exist_ok=True)

    print("Loading WLTC cycle...")

    t, v = load_cycle(
        "data/wltc_class3b.csv"
    )

    results = []

    total_experiments = (
        len(K_VALUES) * len(TARGET_SOC_VALUES)
    )

    experiment_number = 0

    for target_soc in TARGET_SOC_VALUES:

        for K in K_VALUES:

            experiment_number += 1

            print(
                f"\nExperiment {experiment_number}/{total_experiments}"
            )

            print(
                f"K = {K}, Target SOC = {target_soc * 100:.0f}%"
            )

            result = run_feedback_simulation(
                t=t,
                v=v,
                K=K,
                target_soc=target_soc,
            )

            results.append(result)

            print(
                f"Final SOC: {result['final_soc'] * 100:.2f}% | "
                f"Fuel: {result['fuel_energy_kwh']:.4f} kWh | "
                f"Equivalent fuel estimate: "
                f"{result['equivalent_fuel_estimate_kwh']:.4f} kWh"
            )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n========== SOC FEEDBACK SENSITIVITY ==========\n")

    display_columns = [
        "K",
        "target_soc",
        "final_soc",
        "fuel_energy_kwh",
        "equivalent_fuel_estimate_kwh",
        "regen_mechanical_kwh",
        "friction_braking_kwh",
        "battery_loss_kwh",
        "max_temperature_c",
        "soc_ceiling_steps",
    ]

    print(
        comparison[display_columns].to_string(
            index=False
        )
    )

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
