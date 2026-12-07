import numpy as np
from stable_baselines3 import PPO
from pathlib import Path
import matplotlib.pyplot as plt

from or_gym.envs.supply_chain.inventory_management import (
    InvManagementBacklogEnv
)

from train_ppo import ScaleActions, FloatObservations


NUM_EPISODES = 100
SEED = 2026


def evaluate_policy(model=None):

    raw_env = InvManagementBacklogEnv()

    if model is None:
        env = raw_env
    else:
        env = FloatObservations(ScaleActions(raw_env))

    rewards = []
    fill_rates = []
    final_backlogs = []
    backlog_days = []
    average_orders = []

    for episode in range(NUM_EPISODES):

        # Identical random demand for both policies.
        np.random.seed(SEED + episode)

        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:

            if model is None:
                action = np.array(
                    [20, 20, 20], dtype=np.int16
                )
            else:
                action, _ = model.predict(
                    state, deterministic=True
                )

            state, reward, done, info = env.step(action)
            total_reward += reward

        # Collect operational statistics.
        demand = np.sum(raw_env.D)
        sales = np.sum(raw_env.S[:, 0])

        fill_rate = sales / demand if demand > 0 else 1.0

        rewards.append(total_reward)
        fill_rates.append(fill_rate)
        final_backlogs.append(raw_env.B[-1, 0])

        backlog_days.append(
            np.sum(raw_env.B[:, 0] > 0)
        )

        average_orders.append(
            np.mean(raw_env.action_log, axis=0)
        )

    env.close()

    return {
        "reward": np.mean(rewards),
        "reward_std": np.std(rewards),
        "fill_rate": np.mean(fill_rates) * 100,
        "final_backlog": np.mean(final_backlogs),
        "backlog_days": np.mean(backlog_days),
        "orders": np.mean(average_orders, axis=0),
    }


def print_results(name, results):

    print(f"\n===== {name} =====")
    print(f"Average reward: {results['reward']:.2f}")
    print(f"Reward std: {results['reward_std']:.2f}")
    print(f"Demand fulfilled: {results['fill_rate']:.2f}%")
    print(f"Final backlog: {results['final_backlog']:.2f}")
    print(f"Backlog days: {results['backlog_days']:.2f}")
    print(
        "Average daily orders:",
        np.round(results["orders"], 2)
    )


def main():

    print("Evaluating operational performance...")

    model = PPO.load(
        "models/ppo_inventory_second_try",
        device="cpu"
    )

    fixed = evaluate_policy()
    ppo = evaluate_policy(model)


    # Save figures for the midterm presentation.
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    policies = ["Fixed Policy", "Extended PPO"]

    # Average reward comparison
    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        policies,
        [fixed["reward"], ppo["reward"]]
    )
    plt.bar_label(bars, fmt="%.2f", padding=3)
    plt.ylabel("Average Episode Reward")
    plt.title("Average Reward Comparison (100 Episodes)")
    plt.ylim(0, 450)
    plt.tight_layout()
    plt.savefig(
        results_dir / "ppo_reward_comparison.png",
        dpi=300
    )
    plt.close()

    # Demand fulfillment comparison
    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        policies,
        [fixed["fill_rate"], ppo["fill_rate"]]
    )
    plt.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )
    plt.ylabel("Demand Fulfilled (%)")
    plt.title("Inventory Demand Fulfillment (100 Episodes)")
    plt.ylim(0, 110)
    plt.tight_layout()
    plt.savefig(
        results_dir / "ppo_demand_comparison.png",
        dpi=300
    )
    plt.close()

    print("\nComparison graphs saved to results/")


    print_results("FIXED POLICY", fixed)
    print_results("EXTENDED PPO", ppo)

    print("\n===== DIFFERENCE (PPO - FIXED) =====")
    print(
        f"Reward: {ppo['reward'] - fixed['reward']:+.2f}"
    )
    print(
        "Demand fulfilled:",
        f"{ppo['fill_rate'] - fixed['fill_rate']:+.2f}",
        "percentage points"
    )


if __name__ == "__main__":
    main()
