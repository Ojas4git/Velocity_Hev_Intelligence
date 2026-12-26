
import os
import pandas as pd

from simulation.core import load_cycle, simulate


def evaluate_sac_model(model_path, controller_name, t, v):
    """Evaluate a trained SAC model using shared power allocation."""

    from stable_baselines3 import SAC

    model = SAC.load(model_path)

    def policy(obs):
        action, _ = model.predict(obs, deterministic=True)
        return (float(action[0]) + 1.0) * 30.0

    df, summary = simulate(
        t,
        v,
        mode="rl",
        engine_policy=policy,
        initial_soc=0.70
    )

    filename = f"results/{controller_name}_v2_timeseries.csv"
    df.to_csv(filename, index=False)

    return {"controller": controller_name, **summary}


def main():
    os.makedirs("results", exist_ok=True)

    # Same WLTC cycle and initial SOC for every controller.
    t, v = load_cycle("data/wltc_class3b.csv")

    rows = []

    # 1. Rule-Based EMS
    df_rule, summary_rule = simulate(
        t, v, mode="rule", initial_soc=0.70
    )

    df_rule.to_csv(
        "results/Rule-Based_EMS_v2_timeseries.csv",
        index=False
    )

    rows.append({
        "controller": "Rule-Based EMS",
        **summary_rule
    })

    # 2. Original SAC
    rows.append(
        evaluate_sac_model(
            "results/sac_model",
            "Original_SAC",
            t,
            v
        )
    )

    # 3. Charge-Sustaining SAC
    rows.append(
        evaluate_sac_model(
            "results/sac_model_charge",
            "Charge_SAC",
            t,
            v
        )
    )

    # 4. New SAC trained with redesigned reward
    rows.append(
        evaluate_sac_model(
            "results/sac_model_reward_v2",
            "Reward_V2_SAC",
            t,
            v
        )
    )

    # 5. New SAC trained with SOC tracking reward
    rows.append(
        evaluate_sac_model(
            "results/sac_model_reward_v3",
            "Reward_V3_SAC",
            t,
            v
        )
    )

    comparison = pd.DataFrame(rows)

    comparison.to_csv(
        "results/controller_comparison_reward_v3.csv",
        index=False
    )

    print("\n========== FIVE-CONTROLLER COMPARISON ==========\n")
    print(comparison.to_string(index=False))

    print("\nNew evaluation files saved:")
    print("results/Rule-Based_EMS_v2_timeseries.csv")
    print("results/Original_SAC_v2_timeseries.csv")
    print("results/Charge_SAC_v2_timeseries.csv")
    print("results/Reward_V2_SAC_v2_timeseries.csv")
    print("results/controller_comparison_reward_v2.csv")


if __name__ == "__main__":
    main()

