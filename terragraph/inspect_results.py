"""Independently inspect paired outcomes without importing PyTorch.

Example: python -m terragraph.inspect_results gcn no_edges --condition noise-2
"""
import argparse
from pathlib import Path
import numpy as np


def compare(out, left, right, condition):
    with np.load(Path(out) / "predictions.npz") as d:
        models, conditions = d["models"].tolist(), d["conditions"].tolist()
        k = conditions.index(condition)
        probs = d["probabilities"]
        labels = d["labels"]
        for j, seed in enumerate(d["seeds"]):
            a, b = [probs[models.index(model), j, k].argmax(1) == labels for model in (left, right)]
            print(f"Seed {seed}  /  {condition}  /  {len(labels)} tiles")
            print(f"Both correct   {(a & b).sum()}")
            print(f"Only {left}   {(a & ~b).sum()}")
            print(f"Only {right}   {(b & ~a).sum()}")
            print(f"Both wrong   {(~a & ~b).sum()}")
            print(f"Accuracy difference   {(a.mean()-b.mean())*100:+.2f} pp")
            for role, mask in [(left, a & ~b), (right, b & ~a)]:
                print(f"First examples where only {role} is right")
                for name in d["names"][mask][:3]:
                    print(f"  {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--condition", default="clean")
    parser.add_argument("--out", default="results/pilot")
    args = parser.parse_args()
    compare(args.out, args.left, args.right, args.condition)
