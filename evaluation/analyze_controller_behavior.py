
"""
Controller Behaviour and Energy-Flow Analysis

Compares:
1. SOC Feedback K5
2. Residual SAC

Driving cycles:
1. WLTC Class 3b
2. EPA FTP-75

Uses existing timeseries files. Does not rerun simulations,
modify controllers, or overwrite previous experiment results.
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. CONFIGURATION
# =========================================================

EXPERIMENT_DIR = (
    "results/driving_cycle_generalization_20261112_174302"
)

CYCLES = {
    "WLTC_Class3b": {
        "folder": "WLTC_Class3b",
        "distance_km": 23.2663,
    },
    "EPA_FTP75": {
        "folder": "EPA_FTP75",
        "distance_km": 17.7694376522,
    },
}

CONTROLLERS = {
    "Feedback_K5": "final_comparison_soc_feedback_k5_timeseries.csv",
    "Residual_SAC": "final_comparison_residual_sac_timeseries.csv",
}

EPSILON = 1e-6

OUTPUT_DIR = os.path.join(
    EXPERIMENT_DIR,
    "controller_behavior_analysis_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)


# =========================================================
# 2. ENERGY INTEGRATION
# =========================================================

def integrate_kwh(power_kw, time_s):

    return float(
        np.trapezoid(
            np.asarray(power_kw, dtype=float),
            np.asarray(time_s, dtype=float)
        ) / 3600.0
    )


def duration_percentage(mask, dt):

    total_duration = float(np.sum(dt))

    if total_duration <= 0:
        return 0.0

    return float(
        np.sum(dt[np.asarray(mask, dtype=bool)])
        / total_duration
        * 100.0
    )


# =========================================================
# 3. LOAD AND VALIDATE TIMESERIES
# =========================================================

def load_timeseries(cycle_name, controller_name, filename):

    path = os.path.join(
        EXPERIMENT_DIR,
        CYCLES[cycle_name]["folder"],
        filename
    )

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Timeseries not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "time_s",
        "speed_kmh",
        "wheel_demand_kw",
        "engine_request_kw",
        "engine_kw",
        "motor_kw",
        "battery_kw",
        "fuel_input_kw",
        "battery_loss_kw",
        "soc",
        "temperature_c",
        "soh_proxy",
        "friction_brake_kw",
        "unmet_propulsion_kw",
        "power_balance_error_kw",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{path} is missing columns: {missing}"
        )

    values = df[required_columns].to_numpy(dtype=float)

    if not np.all(np.isfinite(values)):

        raise ValueError(
            f"Non-finite values found in {path}"
        )

    time_s = df["time_s"].to_numpy(dtype=float)

    if np.any(np.diff(time_s) <= 0):

        raise ValueError(
            f"Invalid timestamps in {path}"
        )

    return df


# =========================================================
# 4. CONTROLLER BEHAVIOUR METRICS
# =========================================================

def analyze_controller(df, cycle_name, controller_name):

    t = df["time_s"].to_numpy(dtype=float)

    # Duration associated with each recorded sample.
    dt = np.empty(len(t), dtype=float)

    dt[:-1] = np.diff(t)
    dt[-1] = dt[-2]

    demand = df["wheel_demand_kw"].to_numpy(dtype=float)
    engine = df["engine_kw"].to_numpy(dtype=float)
    motor = df["motor_kw"].to_numpy(dtype=float)
    battery = df["battery_kw"].to_numpy(dtype=float)
    fuel = df["fuel_input_kw"].to_numpy(dtype=float)
    friction = df["friction_brake_kw"].to_numpy(dtype=float)

    soc = df["soc"].to_numpy(dtype=float)
    temperature = df["temperature_c"].to_numpy(dtype=float)

    # -----------------------------------------------------
    # Operating mode classification
    # -----------------------------------------------------

    propulsion = demand > EPSILON
    braking = demand < -EPSILON

    battery_assist = (
        propulsion & (battery > EPSILON)
    )

    battery_charging = (
        propulsion & (battery < -EPSILON)
    )

    regenerative_braking = (
        braking & (battery < -EPSILON)
    )

    battery_idle = (
        np.abs(battery) <= EPSILON
    )

    engine_on = engine > EPSILON

    # -----------------------------------------------------
    # Energy calculations
    # -----------------------------------------------------

    fuel_energy = integrate_kwh(fuel, t)

    battery_discharge = integrate_kwh(
        np.maximum(battery, 0.0),
        t
    )

    battery_charge = integrate_kwh(
        np.maximum(-battery, 0.0),
        t
    )

    battery_net_energy = (
        battery_discharge - battery_charge
    )

    engine_energy = integrate_kwh(engine, t)

    battery_loss = integrate_kwh(
        df["battery_loss_kw"].to_numpy(dtype=float),
        t
    )

    regen_mechanical = integrate_kwh(
        np.where(
            braking,
            np.maximum(-motor, 0.0),
            0.0
        ),
        t
    )

    regen_battery = integrate_kwh(
        np.where(
            braking,
            np.maximum(-battery, 0.0),
            0.0
        ),
        t
    )

    friction_energy = integrate_kwh(
        friction,
        t
    )

    distance_km = CYCLES[cycle_name]["distance_km"]

    # -----------------------------------------------------
    # Summary metrics
    # -----------------------------------------------------

    metrics = {

        "driving_cycle": cycle_name,

        "controller": controller_name,

        "samples": len(df),

        "duration_s": float(t[-1] - t[0]),

        "distance_km": distance_km,

        # Fuel and engine.
        "fuel_energy_kwh": fuel_energy,

        "fuel_kwh_per_100km": (
            fuel_energy / distance_km * 100.0
        ),

        "engine_energy_kwh": engine_energy,

        "engine_on_duration_percent": duration_percentage(
            engine_on, dt
        ),

        # Battery energy.
        "battery_discharge_kwh": battery_discharge,

        "battery_charge_kwh": battery_charge,

        "battery_net_energy_kwh": battery_net_energy,

        "battery_loss_kwh": battery_loss,

        "battery_assist_duration_percent": duration_percentage(
            battery_assist, dt
        ),

        "engine_surplus_charging_duration_percent": (
            duration_percentage(battery_charging, dt)
        ),

        "regenerative_braking_duration_percent": (
            duration_percentage(regenerative_braking, dt)
        ),

        "battery_idle_duration_percent": duration_percentage(
            battery_idle, dt
        ),

        # Braking.
        "regen_mechanical_kwh": regen_mechanical,

        "regen_battery_kwh": regen_battery,

        "friction_braking_kwh": friction_energy,

        # SOC.
        "initial_soc": float(soc[0]),

        "final_soc": float(soc[-1]),

        "soc_change_percentage_points": float(
            (soc[-1] - soc[0]) * 100.0
        ),

        "minimum_soc": float(np.min(soc)),

        "maximum_soc": float(np.max(soc)),

        # Thermal behaviour.
        "initial_temperature_c": float(temperature[0]),

        "maximum_temperature_c": float(
            np.max(temperature)
        ),

        "final_temperature_c": float(
            temperature[-1]
        ),

        # Power allocation checks.
        "max_unmet_propulsion_kw": float(
            df["unmet_propulsion_kw"].abs().max()
        ),

        "max_power_balance_error_kw": float(
            df["power_balance_error_kw"].abs().max()
        ),
    }

    return metrics


# =========================================================
# 5. PLOT GENERATION
# =========================================================

def create_cycle_plots(cycle_name, datasets):

    cycle_plot_dir = os.path.join(
        OUTPUT_DIR,
        cycle_name
    )

    os.makedirs(cycle_plot_dir, exist_ok=True)

    # -----------------------------------------------------
    # Plot 1: SOC trajectory
    # -----------------------------------------------------

    plt.figure(figsize=(11, 5))

    for controller_name, df in datasets.items():

        plt.plot(
            df["time_s"],
            df["soc"] * 100.0,
            label=controller_name
        )

    plt.axhline(
        70.0,
        linestyle="--",
        label="Initial / target SOC (70%)"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Battery SOC (%)")
    plt.title(f"{cycle_name}: SOC Trajectory")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(cycle_plot_dir, "soc_trajectory.png"),
        dpi=200
    )

    plt.close()

    # -----------------------------------------------------
    # Plot 2: Engine and battery power
    # -----------------------------------------------------

    for controller_name, df in datasets.items():

        fig, ax = plt.subplots(
            figsize=(12, 5)
        )

        ax.plot(
            df["time_s"],
            df["engine_kw"],
            label="Engine power"
        )

        ax.plot(
            df["time_s"],
            df["battery_kw"],
            label="Battery power"
        )

        ax.axhline(
            0,
            linestyle="--",
            linewidth=0.8
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Power (kW)")

        ax.set_title(
            f"{cycle_name}: {controller_name} Power Behaviour"
        )

        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        safe_name = controller_name.lower()

        fig.savefig(
            os.path.join(
                cycle_plot_dir,
                f"{safe_name}_power_behavior.png"
            ),
            dpi=200
        )

        plt.close(fig)

    # -----------------------------------------------------
    # Plot 3: Temperature trajectory
    # -----------------------------------------------------

    plt.figure(figsize=(11, 5))

    for controller_name, df in datasets.items():

        plt.plot(
            df["time_s"],
            df["temperature_c"],
            label=controller_name
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Battery temperature (°C)")
    plt.title(f"{cycle_name}: Battery Temperature")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            cycle_plot_dir,
            "temperature_trajectory.png"
        ),
        dpi=200
    )

    plt.close()


# =========================================================
# 6. MAIN
# =========================================================

def main():

    if not os.path.isdir(EXPERIMENT_DIR):

        raise FileNotFoundError(
            f"Experiment directory not found: {EXPERIMENT_DIR}"
        )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=False
    )

    all_metrics = []

    for cycle_name, cycle_info in CYCLES.items():

        print("\n========================================")
        print(f"ANALYSING: {cycle_name}")
        print("========================================")

        datasets = {}

        for controller_name, filename in CONTROLLERS.items():

            print(
                f"Loading {controller_name}..."
            )

            df = load_timeseries(
                cycle_name,
                controller_name,
                filename
            )

            datasets[controller_name] = df

            metrics = analyze_controller(
                df,
                cycle_name,
                controller_name
            )

            all_metrics.append(metrics)

        # Generate plots for this cycle.
        create_cycle_plots(
            cycle_name,
            datasets
        )

    # -----------------------------------------------------
    # Save combined metrics
    # -----------------------------------------------------

    results = pd.DataFrame(all_metrics)

    summary_path = os.path.join(
        OUTPUT_DIR,
        "controller_behavior_summary.csv"
    )

    results.to_csv(
        summary_path,
        index=False
    )

    # -----------------------------------------------------
    # Display selected results
    # -----------------------------------------------------

    display_columns = [

        "driving_cycle",

        "controller",

        "fuel_energy_kwh",

        "battery_discharge_kwh",

        "battery_charge_kwh",

        "battery_net_energy_kwh",

        "battery_assist_duration_percent",

        "engine_surplus_charging_duration_percent",

        "regenerative_braking_duration_percent",

        "regen_mechanical_kwh",

        "regen_battery_kwh",

        "friction_braking_kwh",

        "initial_soc",

        "final_soc",

        "maximum_temperature_c",

        "max_unmet_propulsion_kw",

        "max_power_balance_error_kw",
    ]

    print("\n========================================")
    print("CONTROLLER BEHAVIOUR ANALYSIS")
    print("========================================")

    print(
        results[display_columns].to_string(
            index=False
        )
    )

    print("\nAnalysis saved to:")
    print(OUTPUT_DIR)

    print("\nSummary CSV:")
    print(summary_path)

    print("\nPlots saved separately for each driving cycle.")

    print("\nNo existing simulation results were modified.")


if __name__ == "__main__":

    main()
