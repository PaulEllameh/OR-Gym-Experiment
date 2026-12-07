
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "final_project"
CSV_PATH = OUTPUT / "demand_variation_results.csv"

data = pd.read_csv(CSV_PATH)

POLICIES = {
    "Fixed20": "Fixed Order 20",
    "FixedMatched": "Fixed Order Matched",
    "PPO": "PPO 300K (Trained at Mean 20)"
}


def save_chart(metric, ylabel, title, filename):
    plt.figure(figsize=(9, 5))

    for policy, label in POLICIES.items():
        subset = data[data["policy"] == policy]
        subset = subset.sort_values("mu")

        plt.plot(
            subset["mu"],
            subset[metric],
            marker="o",
            linewidth=2,
            label=label
        )

    plt.title(title)
    plt.xlabel("Average Daily Customer Demand")
    plt.ylabel(ylabel)
    plt.xticks([10, 20, 30, 40])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = OUTPUT / filename
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Saved: {path}")


save_chart(
    "avg_reward",
    "Average Episode Reward",
    "Reward Under Different Customer Demand Levels",
    "demand_variation_reward.png"
)

save_chart(
    "avg_fill_rate",
    "Demand Fulfilled (%)",
    "Customer Fulfillment Under Different Demand Levels",
    "demand_variation_fulfillment.png"
)

save_chart(
    "avg_final_backlog",
    "Average Final Backlog (Units)",
    "Final Backlog Under Different Demand Levels",
    "demand_variation_backlog.png"
)

print("\n===== DEMAND EXPERIMENT GRAPHS COMPLETE =====")
