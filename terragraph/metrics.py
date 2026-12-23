"""Evaluation units are images. Conditions and repeated fits of an image are paired."""
import numpy as np


def scores(y, guess, n_classes=10):
    cm = np.bincount(y * n_classes + guess, minlength=n_classes**2).reshape(n_classes, n_classes)
    f1 = 2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return float((y == guess).mean()), float(f1.mean()), cm


def paired_ci(delta, draws=2000):
    """Percentile bootstrap over test tiles, conditional on fitted models."""
    rng = np.random.default_rng(421)
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 1 or not len(delta):
        raise ValueError("Expected one paired difference per test tile")
    means = []
    for start in range(0, draws, 100):
        ids = rng.integers(len(delta), size=(min(100, draws-start), len(delta)))
        means.extend(delta[ids].mean(axis=1))
    return dict(delta=float(delta.mean()), low=float(np.percentile(means, 2.5)),
                high=float(np.percentile(means, 97.5)))


def summarize(labels, predictions, models, seeds, conds):
    """predictions layout is [model, seed, condition, tile], clean at index 0."""
    if conds[0] != "clean" or len(conds) < 2:
        raise ValueError("Need clean and at least one corruption")
    correct = predictions == labels
    rows, summary = [], {}
    for i, name in enumerate(models):
        acc = correct[i].mean(-1)
        for j, seed in enumerate(seeds):
            for k, c in enumerate(conds):
                a, f, _ = scores(labels, predictions[i, j, k])
                rows.append(dict(model=name, seed=seed, condition=c, accuracy=a, macro_f1=f,
                                 drop_pp=100 * (acc[j, 0] - a)))
        clean = acc[:, 0]
        altered = acc[:, 1:].mean(1)
        summary[name] = dict(clean=float(clean.mean()), corrupted=float(altered.mean()),
                             drop_pp=float((clean-altered).mean() * 100),
                             by_condition=dict(zip(conds, acc.mean(0).tolist())),
                             clean_seeds=clean.tolist(), corrupted_seeds=altered.tolist())
    contrasts = {}
    for a, b in [("gcn", "no_edges"), ("gat", "gcn"), ("vit", "cnn"), ("gcn", "cnn")]:
        if a not in models or b not in models:
            continue
        diff = correct[models.index(a)].astype(float) - correct[models.index(b)]
        contrasts[f"{a}-{b}"] = dict(clean=paired_ci(diff[:, 0].mean(0)),
                                     corrupted=paired_ci(diff[:, 1:].mean((0, 1))))
    return rows, dict(models=summary, contrasts=contrasts)
