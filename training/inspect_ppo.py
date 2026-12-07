import numpy as np
from stable_baselines3 import PPO

from or_gym.envs.supply_chain.inventory_management import (
    InvManagementBacklogEnv
)

from train_ppo import ScaleActions, FloatObservations


def main():

    model = PPO.load(
        "models/ppo_inventory_second_try",
        device="cpu"
    )

    raw_env = InvManagementBacklogEnv()
    action_wrapper = ScaleActions(raw_env)
    env = FloatObservations(action_wrapper)

    np.random.seed(2026)
    state = env.reset()

    total_reward = 0.0
    all_orders = []

    print("===== PPO INVENTORY DECISIONS =====\n")

    for day in range(30):

        action, _ = model.predict(
            state,
            deterministic=True
        )

        # Translate PPO action into real order quantities.
        orders = action_wrapper.action(action)

        state, reward, done, info = env.step(action)

        all_orders.append(orders.copy())
        total_reward += reward

        inventory = raw_env.I[raw_env.period]
        demand = raw_env.D[day]
        backlog = raw_env.B[day, 0]

        print(f"Day {day + 1}")
        print(f"  PPO action: {np.round(action, 2)}")
        print(f"  Orders requested: {orders}")
        print(f"  Inventory: {inventory}")
        print(f"  Demand: {demand:.0f}")
        print(f"  Retailer backlog: {backlog:.0f}")
        print(f"  Reward: {reward:.2f}")
        print()

        if done:
            break

    all_orders = np.array(all_orders)

    print("===== SUMMARY =====")
    print(f"Total reward: {total_reward:.2f}")
    print("Average daily orders per stage:",
          np.round(all_orders.mean(axis=0), 2))

    env.close()


if __name__ == "__main__":
    main()
