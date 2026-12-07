import argparse
import csv
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from or_gym.envs.supply_chain.inventory_management import (
    InvManagementLostSalesEnv,
)

from train_ppo import ScaleActions, FloatObservations


ROOT = Path(__file__).resolve().parents[1]


def evaluate(model, episodes, seed):
    raw_env = InvManagementLostSalesEnv()

    if model is None:
        env = raw_env
    else:
        env = FloatObservations(ScaleActions(raw_env))

    results = []

    for episode in range(episodes):
        np.random.seed(seed + episode)

        observation = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            if model is None:
                action = np.array(
                    [20, 20, 20], dtype=np.int16
                )
            else:
                action, _ = model.predict(
                    observation, deterministic=True
                )

            observation, reward, done, info = env.step(
                action
            )
            total_reward += reward

        total_demand = np.sum(raw_env.D)
        total_sales = np.sum(raw_env.S[:, 0])
        total_lost_sales = np.sum(raw_env.LS[:, 0])

        assert np.isclose(
            total_demand,
            total_sales + total_lost_sales
        ), "Lost-sales accounting mismatch!"

        results.append({
            "episode": episode + 1,
            "reward": total_reward,
            "fill_rate": (
                total_sales / total_demand
                if total_demand > 0 else 1.0
            ),
            "lost_sales": total_lost_sales,
            "lost_sales_days": np.sum(
                raw_env.LS[:, 0] > 0
            ),
            "orders": raw_env.action_log.mean(axis=0),
            "demand_sequence": raw_env.D.copy(),
        })

    env.close()
    return results


def summarize(name, results):
    rewards = np.array([
        r["reward"] for r in results
    ])
    fills = np.array([
        r["fill_rate"] for r in results
    ])
    lost_sales = np.array([
        r["lost_sales"] for r in results
    ])
    lost_days = np.array([
        r["lost_sales_days"] for r in results
    ])
    orders = np.array([
        r["orders"] for r in results
    ])

    print(f"\n===== {name} =====")
    print(f"Average reward: {rewards.mean():.2f}")
    print(f"Reward std: {rewards.std():.2f}")
    print(f"Demand fulfilled: {fills.mean() * 100:.2f}%")
    print(f"Average lost sales: {lost_sales.mean():.2f}")
    print(f"Days with lost sales: {lost_days.mean():.2f}")
    print(
        "Average daily orders:",
        np.round(orders.mean(axis=0), 2)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be positive")

    model_path = ROOT / args.model

    if not model_path.is_file():
        parser.error(f"Model not found: {model_path}")

    print(f"Loading model: {model_path}")

    model = PPO.load(str(model_path), device="cpu")

    start = time.perf_counter()

    fixed = evaluate(None, args.episodes, args.seed)
    ppo = evaluate(model, args.episodes, args.seed)

    elapsed = time.perf_counter() - start

    for f, p in zip(fixed, ppo):
        np.testing.assert_array_equal(
            f["demand_sequence"],
            p["demand_sequence"]
        )

    summarize("FIXED POLICY - LOST SALES", fixed)
    summarize("PPO - LOST SALES", ppo)

    output = model_path.parent / (
        f"{model_path.stem}_evaluation_{args.episodes}.csv"
    )

    with open(output, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Episode",
            "Fixed Reward",
            "PPO Reward",
            "Fixed Fill Rate",
            "PPO Fill Rate",
            "Fixed Lost Sales",
            "PPO Lost Sales",
            "Fixed Lost Sales Days",
            "PPO Lost Sales Days",
        ])

        for f, p in zip(fixed, ppo):
            writer.writerow([
                f["episode"],
                round(f["reward"], 4),
                round(p["reward"], 4),
                round(f["fill_rate"], 4),
                round(p["fill_rate"], 4),
                f["lost_sales"],
                p["lost_sales"],
                f["lost_sales_days"],
                p["lost_sales_days"],
            ])

    print(f"\nEvaluation duration: {elapsed:.2f} seconds")
    print(f"Results saved: {output}")


if __name__ == "__main__":
    main()
