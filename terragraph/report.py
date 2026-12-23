"""Build a standalone HTML explorer without network requests or a server."""
import base64
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .data import decode, digest
from .metrics import scores
from .vision import corrupt, graph


def tile_view(rgb, segments):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG", compress_level=2)
    x, a, _ = graph(rgb, segments)
    return dict(img=base64.b64encode(buf.getvalue()).decode("ascii"),
                xy=np.round(x[:, 6:8].astype(float) * 63 + .5, 2).tolist(),
                edges=np.argwhere(np.triu(a, 1)).tolist())


def report(out):
    out = Path(out)
    info = json.loads((out / "run.json").read_text())
    cfg = info["config"]
    data = Path(cfg["data"]) / "tiles.zip"
    if digest(data) != info["source"]["tiles"]:
        raise ValueError("Wrong tiles for this run.")
    payload = dict(summary=json.loads((out / "summary.json").read_text()),
                   cfg=cfg, examples=[], matrices=[])
    with np.load(out / "predictions.npz") as d, zipfile.ZipFile(data) as tiles:
        p, y = d["probabilities"], d["labels"]
        conds = d["conditions"].tolist()
        payload.update(classes=d["classes"].tolist(), conditions=conds, total=len(y))
        for model in p.argmax(-1):
            payload["matrices"].append([
                scores(np.tile(y, len(model)), model[:, k].ravel())[2].tolist()
                for k in range(len(conds))])
        names = d["names"]
        for label in range(len(payload["classes"])):
            for i in np.flatnonzero(y == label)[:3]:
                key = str(names[i])
                rgb = decode(tiles.read(key))
                panels = [tile_view(corrupt(rgb, c, key), cfg["segments"]) for c in conds]
                payload["examples"].append(dict(label=label, name=key.split("/")[-1], panels=panels,
                    probs=p[:, :, :, i].mean(1).astype(float).round(6).tolist()))
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    (out / "index.html").write_text(template.replace("__EXPERIMENT__", encoded), encoding="utf8")
    print("Open", out / "index.html")
