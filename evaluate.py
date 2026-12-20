"""Evaluate completed PPO checkpoints over the same ten episodes."""

import argparse
import json

import jax
import numpy as np
import torch

from inference import (
    ENV_NAME,
    apply_mjx_overrides_to_playground_cfg,
    build_runner,
    registry,
    rollout_single_episode,
)
from device_utils import default_torch_device
from run_experiments import EXPERIMENTS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    unknown = set(args.names) - {experiment["name"] for experiment in EXPERIMENTS}
    if unknown:
        parser.error(f"Unknown experiments: {', '.join(sorted(unknown))}")
    runs = []
    for experiment in EXPERIMENTS:
        if args.names and experiment["name"] not in args.names:
            continue
        directory = ROOT / "logs" / experiment["name"]
        checkpoint = directory / f"model_{experiment['final_iteration']}.pt"
        if checkpoint.is_file() and (directory / "timing.json").is_file():
            runs.append(checkpoint)
    if not runs:
        parser.error("No completed training runs to evaluate")

    torch.manual_seed(args.seed)
    device = default_torch_device(args.device)
    config = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(config)
    env = registry.load(ENV_NAME, config=config)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    runner = build_runner(str(runs[0]), device)

    for index, checkpoint in enumerate(runs):
        if index:
            runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)
        episodes = []
        for seed in range(args.seed, args.seed + 10):
            trajectory, reward, grasp, success, distance = rollout_single_episode(
                env, policy, jax.random.PRNGKey(seed), config.episode_length,
                isinstance(env.observation_size, dict), reset, step,
            )
            closest = min(float(np.linalg.norm(np.asarray(state.data.site_xpos[env._gripper_site])
                                               - np.asarray(state.data.qpos[9:12])))
                          for state in trajectory)
            if not np.isfinite([reward, distance, closest]).all():
                raise ValueError(f"Invalid rollout for {checkpoint.parent.name}, seed {seed}")
            episodes.append({"seed": seed, "reward": reward, "grasp": bool(grasp),
                             "success": bool(success), "distance_m": distance,
                             "closest_gripper_m": closest})
        output = checkpoint.parent / "evaluation.json"
        result = {"checkpoint": checkpoint.name, "device": device, "episodes": episodes}
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(output)
        print(f"{checkpoint.parent.name}: {sum(ep['success'] for ep in episodes)}/10", flush=True)


if __name__ == "__main__":
    main()
