
import argparse
import json
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

from or_gym.envs.supply_chain.inventory_management import (
    InvManagementLostSalesEnv
)

from train_ppo import ScaleActions, FloatObservations


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--timesteps", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.0003)

    args = parser.parse_args()

    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")

    run_dir = ROOT / "runs" / args.name

    if run_dir.exists():
        raise FileExistsError(
            f"Experiment '{args.name}' already exists. "
            "Choose a new name to avoid overwriting results."
        )

    run_dir.mkdir(parents=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir()

    print(f"\nExperiment: {args.name}")
    print(f"Requested timesteps: {args.timesteps}")
    print(f"Device: {args.device}")

    env = InvManagementLostSalesEnv()

    env = ScaleActions(env)
    env = FloatObservations(env)

    env = Monitor(
        env,
        filename=str(run_dir / "monitor")
    )

    policy_kwargs = {
        "net_arch": {
            "pi": [128, 128, 128],
            "vf": [128, 128, 128]
        }
    }

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=args.learning_rate,
        n_steps=256,
        batch_size=64,
        n_epochs=5,
        gamma=0.99,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        device=args.device,
        verbose=1
    )

    logger = configure(
        str(run_dir),
        ["stdout", "csv"]
    )
    model.set_logger(logger)

    checkpoint_callback = CheckpointCallback(
        save_freq=25000,
        save_path=str(checkpoint_dir),
        name_prefix="ppo_inventory"
    )

    print("\nStarting PPO training...")
    start_time = time.perf_counter()

    model.learn(
        total_timesteps=args.timesteps,
        callback=checkpoint_callback
    )

    elapsed = time.perf_counter() - start_time

    model.save(str(run_dir / "final_model"))

    summary = {
        "experiment": args.name,
        "environment": "InvManagement-v1",
        "requested_timesteps": args.timesteps,
        "actual_timesteps": model.num_timesteps,
        "training_seconds": round(elapsed, 2),
        "device": str(model.device),
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "gamma": 0.99,
        "network": [128, 128, 128],
        "n_steps": 256,
        "batch_size": 64,
        "n_epochs": 5
    }

    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n===== TRAINING COMPLETE =====")
    print(f"Actual timesteps: {model.num_timesteps}")
    print(f"Training duration: {elapsed:.2f} seconds")
    print(f"Results saved in: {run_dir}")

    env.close()


if __name__ == "__main__":
    main()
