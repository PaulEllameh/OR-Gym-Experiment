from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RUN = ROOT / "runs" / "ppo_v1_300k_3layer"

OUTPUT = ROOT / "results" / "final_project"
OUTPUT.mkdir(parents=True, exist_ok=True)

checkpoints = [
    (
        100000,
        RUN / "checkpoints" /
        "ppo_inventory_100000_steps_evaluation_100.csv"
    ),
    (
        200000,
        RUN / "checkpoints" /
        "ppo_inventory_200000_steps_evaluation_100.csv"
    ),
    (
        300032,
        RUN / "final_model_evaluation_100.csv"
    )
]

steps = []
ppo_rewards = []
fixed_rewards = []
ppo_fulfillment = []
fixed_fulfillment = []
ppo_lost_sales = []
fixed_lost_sales = []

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

    ppo_lost_sales.append(
        data["PPO Lost Sales"].mean()
    )
    fixed_lost_sales.append(
        data["Fixed Lost Sales"].mean()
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

    plt.xticks(
        steps,
        ["100K", "200K", "300K"]
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = OUTPUT / filename
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Saved: {path}")


save_chart(
    "Lost Sales PPO: Average Reward",
    "Average Episode Reward",
    ppo_rewards,
    fixed_rewards,
    "v1_training_reward.png"
)

save_chart(
    "Lost Sales PPO: Demand Fulfillment",
    "Demand Fulfilled (%)",
    ppo_fulfillment,
    fixed_fulfillment,
    "v1_training_fulfillment.png"
)

save_chart(
    "Lost Sales PPO: Average Lost Sales",
    "Average Lost Sales (Units)",
    ppo_lost_sales,
    fixed_lost_sales,
    "v1_training_lost_sales.png"
)

print("\n===== LOST SALES CHECKPOINT SUMMARY =====")

for i, timestep in enumerate(steps):
    print(
        f"{timestep:>6} steps | "
        f"Reward: {ppo_rewards[i]:7.2f} | "
        f"Fulfillment: {ppo_fulfillment[i]:6.2f}% | "
        f"Lost Sales: {ppo_lost_sales[i]:7.2f}"
    )
