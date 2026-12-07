
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "ppo_v0_100k_3layer"
OUTPUT = ROOT / "results" / "final_project"
OUTPUT.mkdir(parents=True, exist_ok=True)

checkpoints = [
    (
        25000,
        RUN / "checkpoints" /
        "ppo_inventory_25000_steps_evaluation_100.csv"
    ),
    (
        50000,
        RUN / "checkpoints" /
        "ppo_inventory_50000_steps_evaluation_100.csv"
    ),
    (
        75000,
        RUN / "checkpoints" /
        "ppo_inventory_75000_steps_evaluation_100.csv"
    ),
    (
        100096,
        RUN / "evaluation_100.csv"
    )
]

steps = []
ppo_rewards = []
fixed_rewards = []
ppo_fulfillment = []
fixed_fulfillment = []
ppo_backlogs = []
fixed_backlogs = []

for timestep, csv_path in checkpoints:
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    data = pd.read_csv(csv_path)

    steps.append(timestep)
    ppo_rewards.append(data["PPO Reward"].mean())
    fixed_rewards.append(data["Fixed Reward"].mean())

    ppo_fulfillment.append(
        data["PPO Fill Rate"].mean() * 100
    )
    fixed_fulfillment.append(
        data["Fixed Fill Rate"].mean() * 100
    )

    ppo_backlogs.append(
        data["PPO Final Backlog"].mean()
    )
    fixed_backlogs.append(
        data["Fixed Final Backlog"].mean()
    )


def save_chart(title, ylabel, ppo, fixed, filename):
    plt.figure(figsize=(9, 5))

    plt.plot(
        steps,
        ppo,
        marker="o",
        linewidth=2,
        label="PPO (3x128)"
    )

    plt.plot(
        steps,
        fixed,
        linestyle="--",
        linewidth=2,
        label="Fixed Order [20, 20, 20]"
    )

    plt.title(title)
    plt.xlabel("Training Timesteps")
    plt.ylabel(ylabel)
    plt.xticks(steps, ["25K", "50K", "75K", "100K"])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = OUTPUT / filename
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Saved: {path}")


save_chart(
    "PPO Training Progress: Average Reward",
    "Average Episode Reward",
    ppo_rewards,
    fixed_rewards,
    "ppo_training_reward.png"
)

save_chart(
    "PPO Training Progress: Demand Fulfillment",
    "Cumulative Demand Fulfilled (%)",
    ppo_fulfillment,
    fixed_fulfillment,
    "ppo_training_fulfillment.png"
)

save_chart(
    "PPO Training Progress: Final Backlog",
    "Average Final Backlog (Units)",
    ppo_backlogs,
    fixed_backlogs,
    "ppo_training_backlog.png"
)

print("\n===== CHECKPOINT SUMMARY =====")

for i, timestep in enumerate(steps):
    print(
        f"{timestep:>6} steps | "
        f"Reward: {ppo_rewards[i]:7.2f} | "
        f"Fulfillment: {ppo_fulfillment[i]:6.2f}% | "
        f"Backlog: {ppo_backlogs[i]:7.2f}"
    )
