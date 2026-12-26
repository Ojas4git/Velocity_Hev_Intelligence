
import os
import pandas as pd
import matplotlib.pyplot as plt

from simulation.core import simulate


def main():
    os.makedirs("results", exist_ok=True)

    # Load actual WLTC Class 3b dataset
    data = pd.read_csv("data/wltc_class3b.csv")

    if not {"time_s", "speed_kmh"}.issubset(data.columns):
        raise ValueError(
            f"Expected time_s and speed_kmh columns. "
            f"Found: {data.columns.tolist()}"
        )

    t = data["time_s"].to_numpy(dtype=float)
    v = data["speed_kmh"].to_numpy(dtype=float)

    print("=== WLTC CLASS 3b DATASET ===")
    print(f"Samples: {len(t)}")
    print(f"Duration: {t[-1] - t[0]:.1f} seconds")
    print(f"Maximum speed: {v.max():.2f} km/h")

    # Run rule-based simulation
    df, summary = simulate(t, v, mode="rule")

    # Save results
    df.to_csv(
        "results/wltc_class3b_rule_based_timeseries.csv",
        index=False
    )

    print("\n=== WLTC CLASS 3b RULE-BASED RESULTS ===")
    for key, value in summary.items():
        print(f"{key}: {value:.6f}")

    # Plot results
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    ax[0].plot(df.time_s, df.speed_kmh)
    ax[0].set_ylabel("Speed (km/h)")
    ax[0].set_title("WLTC Class 3b Driving Cycle")
    ax[0].grid()

    ax[1].plot(df.time_s, df.wheel_demand_kw, label="Wheel demand")
    ax[1].plot(df.time_s, df.engine_kw, label="Engine")
    ax[1].plot(df.time_s, df.motor_kw, label="Motor")
    ax[1].set_ylabel("Power (kW)")
    ax[1].legend()
    ax[1].grid()

    ax[2].plot(df.time_s, df.soc * 100, label="SOC (%)")
    ax[2].set_ylabel("SOC (%)")
    ax[2].set_xlabel("Time (s)")
    ax[2].grid()

    ax2 = ax[2].twinx()
    ax2.plot(
        df.time_s,
        df.temperature_c,
        label="Battery temperature"
    )
    ax2.set_ylabel("Temperature (°C)")

    fig.tight_layout()
    fig.savefig(
        "results/wltc_class3b_baseline.png",
        dpi=200
    )
    plt.show()


if __name__ == "__main__":
    main()
