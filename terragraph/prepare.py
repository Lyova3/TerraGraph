"""Cache a fixed split once for all architectures and optimization seeds."""
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import skimage
import PIL

from .data import digest, load, sha
from .vision import conditions, corrupt, graph, pack


def transform(item):
    name, y, raw, condition, segments = item
    rgb = corrupt(raw, condition, name)
    x, a, _ = graph(rgb, segments)
    return rgb, x, a


def subset(groups, limits):
    """Optional small per-class cap, always after splitting."""
    if limits:
        for split, n in zip(("train", "val", "test"), limits, strict=True):
            counts = {}
            rows = []
            for row in groups[split]:
                y = row[1]
                if counts.get(y, 0) < n:
                    rows.append(row)
                    counts[y] = counts.get(y, 0) + 1
            groups[split] = rows
    return groups


def make_cache(cfg, workers):
    root = Path(cfg["data"])
    info = dict(split=digest(root / "split.csv"), tiles=digest(root / "tiles.zip"),
                segments=cfg["segments"], limits=cfg.get("limits"), skimage=skimage.__version__,
                pillow=PIL.__version__, numpy=np.__version__,
                code=[digest(Path(__file__).with_name(f)) for f in
                      ("vision.py", "prepare.py", "data.py")])
    out = Path(".cache") / sha(json.dumps(info, sort_keys=True).encode())[:16]
    out.mkdir(parents=True, exist_ok=True)
    (out / "source.json").write_text(json.dumps(info, indent=2))
    jobs = [("train", "clean"), ("val", "clean")]
    jobs += [("test", c) for c in conditions(cfg["kinds"], cfg["levels"])]
    pending = [(s, c) for s, c in jobs if not (out / f"{s}_{c}.npz").exists()]
    if pending:
        groups = subset(load(root), info["limits"])
        context = (ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
                   if workers else nullcontext())
        with context as pool:
            for split, condition in pending:
                rows = groups[split]
                args = [(name, y, im, condition, cfg["segments"]) for name, y, im in rows]
                it = pool.map(transform, args, chunksize=40) if pool else map(transform, args)
                rgb, x, a = zip(*it)
                xpad, edges = pack(list(zip(x, a)))
                tmp = out / f"{split}_{condition}.tmp.npz"
                np.savez(tmp, names=[r[0] for r in rows], y=[r[1] for r in rows],
                         rgb=np.stack(rgb), x=xpad, a=edges)
                tmp.replace(out / f"{split}_{condition}.npz")
                print(f"Cached {split}/{condition} ({len(rows)} tiles)", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()
    print(make_cache(json.loads(Path(args.config).read_text()), args.workers))
