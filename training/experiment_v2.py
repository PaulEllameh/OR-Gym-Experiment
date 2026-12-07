
import argparse
import json
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from or_gym.envs.supply_chain.inventory_management import (
    InvManagementBacklogEnv,
)

from train_ppo import ScaleActions, FloatObservations


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--source", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--additional-timesteps",
        type=int,
        required=True
    )
    parser.add_argument("--device", default="cpu")

    args = parser.parse_args()

    if args.additional_timesteps <= 0:
        parser.error("--additional-timesteps must be positive")

    source = ROOT / args.source

    if not source.is_file():
        parser.error(f"Source model not found: {source}")

    run_dir = ROOT / "runs" / args.name

    if run_dir.exists():
        parser.error(
            f"Experiment folder already exists: {run_dir}"
        )

    run_dir.mkdir(parents=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir()

    env = InvManagementBacklogEnv()
    env = ScaleActions(env)
    env = FloatObservations(env)
    env = Monitor(
        env,
        filename=str(run_dir / "monitor")
    )

    model = PPO.load(
        str(source),
        env=env,
        device=args.device
    )

    initial_steps = model.num_timesteps

    print("\n===== CONTINUING PPO TRAINING =====")
    print(f"Source: {source}")
    print(f"Starting timestep: {initial_steps}")
    print(f"Additional timesteps: {args.additional_timesteps}")
    print(f"Device: {model.device}")

    logger = configure(
        str(run_dir),
        ["stdout", "csv"]
    )
    model.set_logger(logger)

    callback = CheckpointCallback(
        save_freq=25000,
        save_path=str(checkpoint_dir),
        name_prefix="ppo_inventory"
    )

    start_time = time.perf_counter()

    model.learn(
        total_timesteps=args.additional_timesteps,
        reset_num_timesteps=False,
        callback=callback
    )

    elapsed = time.perf_counter() - start_time

    model.save(str(run_dir / "final_model"))

    summary = {
        "experiment": args.name,
        "source_model": str(source),
        "environment": "InvManagement-v0",
        "starting_timesteps": initial_steps,
        "requested_additional_timesteps": args.additional_timesteps,
        "final_total_timesteps": model.num_timesteps,
        "training_seconds": round(elapsed, 2),
        "device": str(model.device),
        "learning_rate": 0.0003,
        "gamma": 0.99,
        "network": [128, 128, 128]
    }

    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n===== CONTINUED TRAINING COMPLETE =====")
    print(f"Starting timesteps: {initial_steps}")
    print(f"Final total timesteps: {model.num_timesteps}")
    print(f"Training duration: {elapsed:.2f} seconds")
    print(f"Results saved in: {run_dir}")

    env.close()


if __name__ == "__main__":
    main()
