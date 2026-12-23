"""Post-hoc sensitivity of a contrast to the chosen perturbation families."""
import argparse
from pathlib import Path
import numpy as np

from .metrics import paired_ci


def family_effects(out, left="gcn", right="no_edges"):
    with np.load(Path(out) / "predictions.npz") as d:
        models = d["models"].tolist()
        correct = (d["probabilities"].argmax(-1) == d["labels"]).astype(float)
        conditions = d["conditions"].tolist()
    diff = (correct[models.index(left)] - correct[models.index(right)]).mean(0)
    families = np.array([s.split("-")[0] for s in conditions])
    for family in dict.fromkeys(families):
        if family == "clean":
            continue
        for mode, mask in (("only", families == family),
                           ("except", (families != "clean") & (families != family))):
            if mask.any():
                yield family, mode, paired_ci(diff[mask].mean(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/pilot")
    parser.add_argument("--left", default="gcn")
    parser.add_argument("--right", default="no_edges")
    args = parser.parse_args()
    print(f"{args.left} minus {args.right} in percentage points, 95% paired tile interval")
    for family, mode, ci in family_effects(args.out, args.left, args.right):
        print(f"{mode} {family}   {100*ci['delta']:+.2f}  "
              f"[{100*ci['low']:+.2f}, {100*ci['high']:+.2f}]")
