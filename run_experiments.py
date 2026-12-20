"""Train the controlled PPO experiments defined in experiments.json."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = json.loads((ROOT / "experiments.json").read_text(encoding="utf-8"))


def train(experiment):
    name = experiment["name"]
    run = ROOT / "logs" / name
    final = run / f"model_{experiment['final_iteration']}.pt"
    if final.is_file() and (run / "timing.json").is_file():
        print(f"{name}: complete", flush=True)
        return
    if run.exists():
        raise SystemExit(f"{run} contains an incomplete run. Move it before restarting.")
    run.mkdir(parents=True)
    command = [sys.executable, "-u", "train.py", "--exp_name", name, *experiment["args"]]
    print(f"{name}: training", flush=True)
    with (run / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not final.is_file():
        raise SystemExit(f"Training returned without the expected checkpoint: {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    selected = parser.parse_args().names
    unknown = set(selected) - {experiment["name"] for experiment in EXPERIMENTS}
    if unknown:
        parser.error(f"Unknown experiments: {', '.join(sorted(unknown))}")
    for experiment in EXPERIMENTS:
        if not selected or experiment["name"] in selected:
            train(experiment)


if __name__ == "__main__":
    main()
