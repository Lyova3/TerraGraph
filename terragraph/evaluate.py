"""Run one locked test sweep. Convert saved probabilities into reproducible summaries."""
import csv
import json
from pathlib import Path

import numpy as np

from .data import CLASSES
from .metrics import summarize
from .vision import conditions


def evaluate(cache, out, device):
    from .train import predict, restore, tensorize
    from .models import GRAPH_MODELS
    out = Path(out)
    run = json.loads((out / "run.json").read_text())
    if run["source"] != json.loads((cache / "source.json").read_text()):
        raise ValueError("Data or processing versions differ from training.")
    cfg = run["config"]
    models, seeds = cfg["models"], cfg["seeds"]
    conds = list(conditions(cfg["kinds"], cfg["levels"]))
    directory = out / "checkpoints"
    nets = {}
    for i, name in enumerate(models):
        for j, seed in enumerate(seeds):
            path = directory / f"{name}_{seed}.pt"
            if not path.with_suffix(".done").exists():
                raise ValueError(f"Training is incomplete for {path}")
            net, state = restore(path, device)
            if (state["name"], state["seed"]) != (name, seed):
                raise ValueError("Unexpected checkpoint")
            if nets and state["stats"] != stats:
                raise ValueError("Mismatched normalization")
            stats = state["stats"]
            nets[i, j] = net
    with np.load(cache / "test_clean.npz") as ref:
        y, names = ref["y"], ref["names"]
    probs = np.empty((len(models), len(seeds), len(conds), len(y), len(CLASSES)), np.float32)
    for k, cond in enumerate(conds):
        with np.load(cache / f"test_{cond}.npz") as d:
            if not (np.array_equal(y, d["y"]) and np.array_equal(names, d["names"])):
                raise ValueError("Test tile order changed!")
            for graph in (False, True):
                inputs = tensorize(d, stats, graph, device)
                for (i, j), net in nets.items():
                    if (models[i] in GRAPH_MODELS) == graph:
                        probs[i, j, k] = predict(net, inputs, cfg["batch_size"]).numpy()
                del inputs
        print("Evaluated", cond, flush=True)
    np.savez_compressed(out / "predictions.npz", probabilities=probs, labels=y, names=names,
                        models=models, seeds=seeds, conditions=conds, classes=CLASSES)
    export(out)


def export(out):
    """Also works on an existing predictions file without torch or data caches."""
    with np.load(out / "predictions.npz") as d:
        scores, summary = summarize(d["labels"], d["probabilities"].argmax(-1),
                                    d["models"].tolist(), d["seeds"].tolist(),
                                    d["conditions"].tolist())
    with (out / "scores.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=scores[0])
        writer.writeheader()
        writer.writerows(scores)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, row in summary["models"].items():
        print(f"{name:<10} clean {row['clean']:.1%}  mean altered {row['corrupted']:.1%}"
              f"  drop {row['drop_pp']:+.2f} pp")
