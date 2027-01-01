"""Run the full experiment grid: 4 models x 2 augmentations x 3 seeds = 24 runs.

Models: your 2023 undergrad CNN (baseline), a small CNN, ResNet-50, ViT-S/16.

Finished runs are skipped, so if Colab disconnects just run this again.
Usage
  python src/run_all.py --cache cache --results results
  python src/run_all.py --models resnet50 vit --seeds 0      # a smaller grid
"""
import argparse
import subprocess
import sys
import os

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["undergrad_cnn", "cnn", "resnet50", "vit"])
ap.add_argument("--augs", nargs="+", default=["basic", "strong"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--cache", default="cache")
ap.add_argument("--results", default="results")
ap.add_argument("--workers", type=int, default=2)
args = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
# seed-major order: after the first 6 runs you already have one full comparison
for seed in args.seeds:
    for model in args.models:
        for aug in args.augs:
            cmd = [sys.executable, os.path.join(here, "train.py"), "--model", model, "--aug", aug,
                   "--seed", str(seed), "--cache", args.cache, "--results", args.results,
                   "--workers", str(args.workers)]
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print(f"!! run {model}/{aug}/s{seed} failed (exit {r.returncode}) - continuing")
