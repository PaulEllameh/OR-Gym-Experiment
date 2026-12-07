from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "final_project"
OUTPUT.mkdir(parents=True, exist_ok=True)

experiments = {
    "0.0001": ROOT / "runs/ppo_v0_lr_0001_100k/"
    "final_model_evaluation_100.csv",

    "0.0003": ROOT / "runs/ppo_v0_100k_3layer/"
    "evaluation_100.csv",

    "0.001": ROOT / "runs/ppo_v0_lr_001_100k/"
    "final_model_evaluation_100.csv",
}

results = []

for learning_rate, path in experiments.items():
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    results.append({
        "learning_rate": learning_rate,
        "reward": df["PPO Reward"].mean(),
        "fulfillment": df["PPO Fill Rate"].mean() * 100,
        "backlog": df["PPO Final Backlog"].mean()
    })

summary = pd.DataFrame(results)

summary_path = OUTPUT / "learning_rate_summary.csv"
summary.to_csv(summary_path, index=False)


def save_chart(metric, title, ylabel, filename):
    plt.figure(figsize=(8, 5))

    plt.bar(
        summary["learning_rate"],
        summary[metric]
    )

    plt.title(title)
    plt.xlabel("PPO Learning Rate")
    plt.ylabel(ylabel)
    plt.tight_layout()

    output_path = OUTPUT / filename
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Saved: {output_path}")


save_chart(
    "reward",
    "PPO Reward by Learning Rate (100K Timesteps)",
    "Average Episode Reward",
    "learning_rate_reward.png"
)

save_chart(
    "fulfillment",
    "Customer Fulfillment by Learning Rate",
    "Demand Fulfilled (%)",
    "learning_rate_fulfillment.png"
)

save_chart(
    "backlog",
    "Final Backlog by Learning Rate",
    "Average Final Backlog (Units)",
    "learning_rate_backlog.png"
)

print("\n===== LEARNING RATE COMPARISON =====")
print(summary.to_string(index=False))
print(f"\nSaved summary: {summary_path}")
