
"""
Driving-Cycle Generalization Experiment

Evaluates four existing HEV controllers on:
1. WLTC Class 3b
2. EPA FTP-75

Reuses the existing controller implementation from
compare_all_controllers.py.

No retraining, controller tuning, or changes to existing models.
Results are saved in a new timestamped directory.
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd

from stable_baselines3 import SAC

from simulation.core import load_cycle
from evaluation import compare_all_controllers as baseline


# =========================================================
# 1. CONFIGURATION
# =========================================================

CYCLES = {
    "WLTC_Class3b": "data/wltc_class3b.csv",
    "EPA_FTP75": "data/ftp75.csv",
}

CONTROLLERS = [
    ("Rule-Based EMS", "rule"),
    ("Original V3 SAC", "v3"),
    ("SOC Feedback K5", "feedback"),
    ("Residual SAC", "residual"),
]

V3_MODEL_PATH = baseline.V3_MODEL_PATH
RESIDUAL_MODEL_PATH = baseline.RESIDUAL_MODEL_PATH

RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = os.path.join(
    "results",
    f"driving_cycle_generalization_{RUN_TIMESTAMP}"
)


# =========================================================
# 2. INPUT VALIDATION
# =========================================================

def validate_cycle(time_s, speed_kmh, cycle_name):

    time_s = np.asarray(time_s, dtype=float)
    speed_kmh = np.asarray(speed_kmh, dtype=float)

    if len(time_s) < 3 or len(speed_kmh) != len(time_s):
        raise ValueError(
            f"{cycle_name}: Invalid time/speed array lengths."
        )

    if not np.all(np.isfinite(time_s)):
        raise ValueError(
            f"{cycle_name}: Non-finite timestamps found."
        )

    if not np.all(np.isfinite(speed_kmh)):
        raise ValueError(
            f"{cycle_name}: Non-finite speed values found."
        )

    if np.any(np.diff(time_s) <= 0):
        raise ValueError(
            f"{cycle_name}: Timestamps must increase strictly."
        )

    if np.any(speed_kmh < 0):
        raise ValueError(
            f"{cycle_name}: Negative speed values found."
        )

    duration = float(time_s[-1] - time_s[0])

    distance_km = float(
        np.trapezoid(speed_kmh, time_s) / 3600.0
    )

    if duration <= 0 or distance_km <= 0:
        raise ValueError(
            f"{cycle_name}: Invalid duration or distance."
        )

    average_speed = distance_km / (duration / 3600.0)

    return {
        "cycle_duration_s": duration,
        "cycle_samples": int(len(time_s)),
        "cycle_distance_km": distance_km,
        "cycle_max_speed_kmh": float(np.max(speed_kmh)),
        "cycle_average_speed_kmh": float(average_speed),
    }


# =========================================================
# 3. MAIN EXPERIMENT
# =========================================================

def main():

    # Create a unique output directory.
    os.makedirs(OUTPUT_DIR, exist_ok=False)

    # Check trained model files.
    for model_path in [
        V3_MODEL_PATH,
        RESIDUAL_MODEL_PATH
    ]:

        if not os.path.exists(model_path):

            raise FileNotFoundError(
                f"Required model not found: {model_path}"
            )

    print("\n==============================================")
    print("DRIVING-CYCLE GENERALIZATION EXPERIMENT")
    print("==============================================")

    print(f"Initial SOC: {baseline.INITIAL_SOC:.2%}")
    print(f"Feedback K: {baseline.FEEDBACK_K}")
    print(f"Target SOC: {baseline.TARGET_SOC:.2%}")
    print(f"Residual scale: {baseline.RESIDUAL_SCALE}")

    print("\nController parameters remain unchanged.")
    print("No model retraining will be performed.")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    # -----------------------------------------------------
    # Load existing SAC models
    # -----------------------------------------------------

    print("\nLoading existing SAC checkpoints...")

    v3_model = SAC.load(V3_MODEL_PATH)

    residual_model = SAC.load(
        RESIDUAL_MODEL_PATH
    )

    all_summaries = []

    # -----------------------------------------------------
    # Evaluate each driving cycle
    # -----------------------------------------------------

    for cycle_name, cycle_path in CYCLES.items():

        print("\n----------------------------------------------")
        print(f"DRIVING CYCLE: {cycle_name}")
        print("----------------------------------------------")

        if not os.path.exists(cycle_path):

            raise FileNotFoundError(
                f"Driving cycle not found: {cycle_path}"
            )

        # Load cycle using the existing project loader.
        time_s, speed_kmh = load_cycle(cycle_path)

        # Validate input data.
        cycle_metrics = validate_cycle(
            time_s,
            speed_kmh,
            cycle_name
        )

        print(
            f"Samples: {cycle_metrics['cycle_samples']}"
        )

        print(
            f"Duration: "
            f"{cycle_metrics['cycle_duration_s']:.1f} seconds"
        )

        print(
            f"Distance: "
            f"{cycle_metrics['cycle_distance_km']:.4f} km"
        )

        print(
            f"Maximum speed: "
            f"{cycle_metrics['cycle_max_speed_kmh']:.3f} km/h"
        )

        print(
            f"Average speed: "
            f"{cycle_metrics['cycle_average_speed_kmh']:.3f} km/h"
        )

        # Create separate folder for each cycle.
        cycle_output_dir = os.path.join(
            OUTPUT_DIR,
            cycle_name
        )

        os.makedirs(
            cycle_output_dir,
            exist_ok=False
        )

        # Redirect existing controller timeseries output.
        baseline.OUTPUT_DIR = cycle_output_dir

        # -------------------------------------------------
        # Evaluate four controllers
        # -------------------------------------------------

        for controller_name, controller_type in CONTROLLERS:

            print(
                f"\nEvaluating {controller_name}..."
            )

            summary = baseline.run_controller(

                name=controller_name,

                controller_type=controller_type,

                t=time_s,

                v=speed_kmh,

                v3_model=v3_model,

                residual_model=residual_model
            )

            # Attach driving-cycle information.
            summary["driving_cycle"] = cycle_name

            summary["cycle_file"] = cycle_path

            summary.update(cycle_metrics)

            # Normalize energy consumption by distance.
            distance_km = cycle_metrics[
                "cycle_distance_km"
            ]

            summary["fuel_energy_kwh_per_100km"] = (
                summary["fuel_energy_kwh"]
                / distance_km
                * 100.0
            )

            summary["equivalent_fuel_kwh_per_100km"] = (
                summary["equivalent_fuel_estimate_kwh"]
                / distance_km
                * 100.0
            )

            all_summaries.append(summary)

            print(
                f"Fuel energy: "
                f"{summary['fuel_energy_kwh']:.4f} kWh"
            )

            print(
                f"Fuel per 100 km: "
                f"{summary['fuel_energy_kwh_per_100km']:.4f} kWh/100 km"
            )

            print(
                f"Final SOC: "
                f"{summary['final_soc']:.2%}"
            )

            print(
                f"Equivalent fuel estimate: "
                f"{summary['equivalent_fuel_estimate_kwh']:.4f} kWh"
            )

    # =====================================================
    # 4. SAVE COMBINED RESULTS
    # =====================================================

    results = pd.DataFrame(all_summaries)

    summary_path = os.path.join(
        OUTPUT_DIR,
        "driving_cycle_generalization_summary.csv"
    )

    results.to_csv(
        summary_path,
        index=False
    )

    # =====================================================
    # 5. DISPLAY RESULTS
    # =====================================================

    display_columns = [

        "driving_cycle",

        "controller",

        "initial_soc",

        "final_soc",

        "min_soc",

        "fuel_energy_kwh",

        "fuel_energy_kwh_per_100km",

        "equivalent_fuel_estimate_kwh",

        "equivalent_fuel_kwh_per_100km",

        "regen_mechanical_kwh",

        "regen_battery_kwh",

        "friction_braking_kwh",

        "battery_loss_kwh",

        "max_temperature_c",

        "final_soh",

        "max_unmet_propulsion_kw",

        "max_power_balance_error_kw"
    ]

    print("\n==============================================")
    print("DRIVING-CYCLE GENERALIZATION RESULTS")
    print("==============================================\n")

    print(
        results[display_columns].to_string(
            index=False
        )
    )

    print("\nResults saved:")
    print(summary_path)

    print(
        "\nIndividual timeseries saved inside:"
    )

    print(OUTPUT_DIR)

    print("\nExperiment completed.")

    print("No model training was performed.")

    print(
        "Existing comparison script and previous "
        "result files were not intentionally modified."
    )


# =========================================================
# 6. EXECUTION
# =========================================================

if __name__ == "__main__":

    main()
