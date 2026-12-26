
import os
from datetime import datetime

import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = "results/driving_cycle_generalization_20261112_174302"

CYCLES = {
    "WLTC_Class3b": "WLTC_Class3b",
    "EPA_FTP75": "EPA_FTP75",
}

CONTROLLERS = {
    "Feedback_K5": "final_comparison_soc_feedback_k5_timeseries.csv",
    "Residual_SAC": "final_comparison_residual_sac_timeseries.csv",
}

EPS = 1e-6

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "engine_allocation_analysis_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def integrate_kwh(power_kw, time_s):

    power_kw = np.asarray(power_kw, dtype=float)
    time_s = np.asarray(time_s, dtype=float)

    if len(power_kw) != len(time_s):
        raise ValueError(
            f"Power/time length mismatch: "
            f"{len(power_kw)} versus {len(time_s)}"
        )

    return float(
        np.trapezoid(power_kw, time_s) / 3600.0
    )


def weighted_mean(values, dt):

    values = np.asarray(values, dtype=float)
    dt = np.asarray(dt, dtype=float)

    if len(values) != len(dt):
        raise ValueError("Weighted mean array length mismatch")

    total_time = np.sum(dt)

    if total_time <= 0:
        return 0.0

    return float(np.sum(values * dt) / total_time)


def correlation(x, y):

    if len(x) < 2:
        return np.nan

    if np.std(x) < EPS or np.std(y) < EPS:
        return np.nan

    return float(np.corrcoef(x, y)[0, 1])


# =========================================================
# MAIN ANALYSIS FUNCTION
# =========================================================

def analyze_file(cycle, controller, filename):

    path = os.path.join(
        BASE_DIR,
        CYCLES[cycle],
        filename
    )

    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = [
        "time_s",
        "wheel_demand_kw",
        "engine_kw",
        "motor_kw",
        "battery_kw",
        "fuel_input_kw",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{path} missing columns: {missing}"
        )

    data = df[required].to_numpy(dtype=float)

    if not np.isfinite(data).all():
        raise ValueError(
            f"Non-finite values found in {path}"
        )

    # -----------------------------------------------------
    # Extract full-length arrays
    # -----------------------------------------------------

    t = df["time_s"].to_numpy(dtype=float)

    demand = df["wheel_demand_kw"].to_numpy(dtype=float)

    engine = df["engine_kw"].to_numpy(dtype=float)

    motor = df["motor_kw"].to_numpy(dtype=float)

    battery = df["battery_kw"].to_numpy(dtype=float)

    fuel = df["fuel_input_kw"].to_numpy(dtype=float)

    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError(
            f"Invalid timestamps in {path}"
        )

    # Duration associated with each sample.
    dt = np.empty(len(t), dtype=float)

    dt[:-1] = np.diff(t)
    dt[-1] = dt[-2]

    # -----------------------------------------------------
    # Propulsion mask
    # -----------------------------------------------------

    propulsion = demand > EPS

    if not np.any(propulsion):
        raise ValueError(
            f"No positive propulsion demand in {path}"
        )

    # Keep filtered arrays only for sample-wise statistics.
    e = engine[propulsion]
    m = motor[propulsion]
    b = battery[propulsion]
    d = demand[propulsion]

    propulsion_dt = dt[propulsion]

    # -----------------------------------------------------
    # Energy integration
    #
    # IMPORTANT:
    # Every integration uses full-length arrays and full
    # time array. np.where applies the propulsion mask.
    # -----------------------------------------------------

    propulsion_demand_energy = integrate_kwh(
        np.maximum(demand, 0.0),
        t
    )

    propulsion_engine_energy = integrate_kwh(
        np.where(
            propulsion,
            np.maximum(engine, 0.0),
            0.0
        ),
        t
    )

    propulsion_motor_energy = integrate_kwh(
        np.where(
            propulsion,
            np.maximum(motor, 0.0),
            0.0
        ),
        t
    )

    propulsion_battery_discharge = integrate_kwh(
        np.where(
            propulsion,
            np.maximum(battery, 0.0),
            0.0
        ),
        t
    )

    total_fuel_energy = integrate_kwh(
        fuel,
        t
    )

    # -----------------------------------------------------
    # Contribution ratios
    # -----------------------------------------------------

    if propulsion_demand_energy > EPS:

        engine_contribution_pct = (
            propulsion_engine_energy /
            propulsion_demand_energy * 100.0
        )

        motor_contribution_pct = (
            propulsion_motor_energy /
            propulsion_demand_energy * 100.0
        )

    else:

        engine_contribution_pct = np.nan
        motor_contribution_pct = np.nan

    # -----------------------------------------------------
    # Engine + motor allocation diagnostic
    # -----------------------------------------------------

    allocation_residual = e + m - d

    # -----------------------------------------------------
    # Operating duration metrics
    # -----------------------------------------------------

    total_propulsion_time = np.sum(propulsion_dt)

    engine_off_time = np.sum(
        propulsion_dt[e <= EPS]
    )

    motor_assist_time = np.sum(
        propulsion_dt[m > EPS]
    )

    battery_discharge_time = np.sum(
        propulsion_dt[b > EPS]
    )

    # -----------------------------------------------------
    # Results
    # -----------------------------------------------------

    metrics = {

        "driving_cycle": cycle,

        "controller": controller,

        "propulsion_duration_s": float(
            total_propulsion_time
        ),

        "propulsion_demand_energy_kwh": (
            propulsion_demand_energy
        ),

        "engine_energy_during_propulsion_kwh": (
            propulsion_engine_energy
        ),

        "motor_energy_during_propulsion_kwh": (
            propulsion_motor_energy
        ),

        "battery_discharge_during_propulsion_kwh": (
            propulsion_battery_discharge
        ),

        "engine_contribution_pct_of_demand": (
            engine_contribution_pct
        ),

        "motor_contribution_pct_of_demand": (
            motor_contribution_pct
        ),

        "average_engine_power_during_propulsion_kw": (
            weighted_mean(
                np.maximum(e, 0.0),
                propulsion_dt
            )
        ),

        "average_motor_power_during_propulsion_kw": (
            weighted_mean(
                np.maximum(m, 0.0),
                propulsion_dt
            )
        ),

        "average_battery_discharge_during_propulsion_kw": (
            weighted_mean(
                np.maximum(b, 0.0),
                propulsion_dt
            )
        ),

        "engine_off_duration_pct_during_propulsion": (
            engine_off_time /
            total_propulsion_time * 100.0
        ),

        "motor_assist_duration_pct_during_propulsion": (
            motor_assist_time /
            total_propulsion_time * 100.0
        ),

        "battery_discharge_duration_pct_during_propulsion": (
            battery_discharge_time /
            total_propulsion_time * 100.0
        ),

        "engine_power_std_during_propulsion_kw": (
            float(np.std(np.maximum(e, 0.0)))
        ),

        "engine_demand_correlation": (
            correlation(d, e)
        ),

        "motor_demand_correlation": (
            correlation(d, m)
        ),

        "mean_engine_motor_allocation_residual_kw": (
            float(np.mean(allocation_residual))
        ),

        "max_absolute_engine_motor_allocation_residual_kw": (
            float(np.max(np.abs(allocation_residual)))
        ),

        "fuel_energy_total_kwh": (
            total_fuel_energy
        ),
    }

    return metrics


# =========================================================
# MAIN
# =========================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=False
    )

    all_results = []

    for cycle in CYCLES:

        print("\n========================================")
        print("DRIVING CYCLE:", cycle)
        print("========================================")

        for controller, filename in CONTROLLERS.items():

            print("Analysing:", controller)

            result = analyze_file(
                cycle,
                controller,
                filename
            )

            all_results.append(result)

    results = pd.DataFrame(all_results)

    output_file = os.path.join(
        OUTPUT_DIR,
        "engine_allocation_summary.csv"
    )

    results.to_csv(
        output_file,
        index=False
    )

    columns = [

        "driving_cycle",

        "controller",

        "propulsion_demand_energy_kwh",

        "engine_energy_during_propulsion_kwh",

        "motor_energy_during_propulsion_kwh",

        "battery_discharge_during_propulsion_kwh",

        "engine_contribution_pct_of_demand",

        "motor_contribution_pct_of_demand",

        "average_engine_power_during_propulsion_kw",

        "average_motor_power_during_propulsion_kw",

        "average_battery_discharge_during_propulsion_kw",

        "engine_off_duration_pct_during_propulsion",

        "motor_assist_duration_pct_during_propulsion",

        "engine_demand_correlation",

        "engine_power_std_during_propulsion_kw",

        "max_absolute_engine_motor_allocation_residual_kw",
    ]

    print("\n========================================")
    print("ENGINE AND MOTOR ALLOCATION RESULTS")
    print("========================================")

    print(
        results[columns].to_string(
            index=False
        )
    )

    print("\nSaved results to:")
    print(output_file)

    print(
        "\nNote: Engine and motor contribution percentages "
        "are based on mechanical output energies. Battery "
        "discharge is electrical energy and is reported separately."
    )

    print(
        "\nThe engine + motor allocation residual is a diagnostic. "
        "It should not automatically be interpreted as a power "
        "balance error."
    )


if __name__ == "__main__":

    main()
