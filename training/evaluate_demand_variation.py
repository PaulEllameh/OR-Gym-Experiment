import csv
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from or_gym.envs.supply_chain.inventory_management import (
    InvManagementBacklogEnv,
)

from train_ppo import ScaleActions, FloatObservations

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "runs" / "ppo_v0_300k_3layer" / "final_model.zip"
OUTPUT_DIR = ROOT / "results" / "final_project"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEMAND_MEANS = [10, 20, 30, 40]
EPISODES = 100
BASE_SEED = 2026

def build_env(mu, wrapped=False):
    raw_env = InvManagementBacklogEnv(dist_param={"mu": mu})
    if wrapped:
        env = FloatObservations(ScaleActions(raw_env))
    else:
        env = raw_env
    return raw_env, env

def run_policy(policy_name, mu, episodes, seed, model=None, fixed_order=20):
    rewards = []
    fill_rates = []
    final_backlogs = []
    backlog_days = []
    avg_orders = []

    for episode in range(episodes):
        if policy_name == "PPO":
            raw_env, env = build_env(mu, wrapped=True)
        else:
            raw_env, env = build_env(mu, wrapped=False)

        np.random.seed(seed + episode)

        obs = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            if policy_name == "PPO":
                action, _ = model.predict(obs, deterministic=True)
            elif policy_name == "Fixed20":
                action = np.array([20, 20, 20], dtype=np.int16)
            elif policy_name == "FixedMatched":
                action = np.array([fixed_order, fixed_order, fixed_order], dtype=np.int16)
            else:
                raise ValueError(f"Unknown policy: {policy_name}")

            obs, reward, done, info = env.step(action)
            total_reward += reward

        total_demand = np.sum(raw_env.D)
        total_sales = np.sum(raw_env.S[:, 0])
        final_backlog = raw_env.B[-1, 0]

        rewards.append(total_reward)
        fill_rates.append(total_sales / total_demand if total_demand > 0 else 1.0)
        final_backlogs.append(final_backlog)
        backlog_days.append(np.sum(raw_env.B[:, 0] > 0))
        avg_orders.append(raw_env.action_log.mean(axis=0))

        env.close()

    return {
        "policy": policy_name,
        "mu": mu,
        "avg_reward": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "avg_fill_rate": float(np.mean(fill_rates) * 100),
        "avg_final_backlog": float(np.mean(final_backlogs)),
        "avg_backlog_days": float(np.mean(backlog_days)),
        "avg_orders_stage_1": float(np.mean([x[0] for x in avg_orders])),
        "avg_orders_stage_2": float(np.mean([x[1] for x in avg_orders])),
        "avg_orders_stage_3": float(np.mean([x[2] for x in avg_orders])),
    }

def main():
    print(f"Loading PPO model: {MODEL_PATH}")
    model = PPO.load(str(MODEL_PATH), device="cpu")

    results = []

    for mu in DEMAND_MEANS:
        print(f"\n===== DEMAND MEAN = {mu} =====")

        fixed20 = run_policy("Fixed20", mu, EPISODES, BASE_SEED, fixed_order=20)
        fixedmatched = run_policy("FixedMatched", mu, EPISODES, BASE_SEED, fixed_order=mu)
        ppo = run_policy("PPO", mu, EPISODES, BASE_SEED, model=model)

        for result in [fixed20, fixedmatched, ppo]:
            results.append(result)
            print(
                f"{result['policy']:>12} | "
                f"Reward: {result['avg_reward']:.2f} | "
                f"Fulfillment: {result['avg_fill_rate']:.2f}% | "
                f"Backlog: {result['avg_final_backlog']:.2f}"
            )

    output_csv = OUTPUT_DIR / "demand_variation_results.csv"

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved results to: {output_csv}")

if __name__ == "__main__":
    main()