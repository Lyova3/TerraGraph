"""Inspect a single RGB tile with any of the selected checkpoints."""
from pathlib import Path
import numpy as np

from .data import CLASSES, decode
from .models import GRAPH_MODELS
from .train import restore, tensorize, predict
from .vision import graph


def infer(image, path):
    model, ck = restore(path, "cpu")
    rgb = decode(Path(image).read_bytes())
    d = {"rgb": rgb[None].copy()}
    use_graph = ck["name"] in GRAPH_MODELS
    if use_graph:
        x, a, _ = graph(rgb, ck["segments"])
        d.update(x=x[None], a=a[None])
    inputs = tensorize(d, ck["stats"], use_graph, "cpu")
    probs = predict(model, inputs, 1)[0].numpy()
    return {CLASSES[i]: float(probs[i]) for i in np.argsort(-probs)}
