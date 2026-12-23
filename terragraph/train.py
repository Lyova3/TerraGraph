"""Train from scratch with fixed batch permutations and validation checkpoint selection."""
import csv
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import digest
from .models import GRAPH_MODELS, make_model


def statistics(cache):
    """Compute separate pixel and valid-node channel statistics only on clean training data."""
    with np.load(cache / "train_clean.npz") as d:
        pixels = d["rgb"].reshape(-1, 3).astype(np.float32) / 255.
        nodes = d["x"][d["a"].diagonal(axis1=1, axis2=2)]
        return {key: [mat.mean(0, dtype=np.float64).tolist(),
                      mat.std(0, dtype=np.float64).clip(1e-6).tolist()]
                for key, mat in (("pixels", pixels), ("nodes", nodes))}


def tensorize(d, stats, graphs, device):
    """Return a tuple of model inputs. Padded nodes are removed from pooling by RegionNet."""
    mu, sd = (torch.tensor(v, dtype=torch.float32) for v in stats["nodes" if graphs else "pixels"])
    if graphs:
        x = (torch.from_numpy(d["x"]) - mu) / sd
        return x.to(device), torch.from_numpy(d["a"]).to(device)
    rgb = (torch.from_numpy(d["rgb"]).float() / 255 - mu) / sd
    return (rgb.permute(0, 3, 1, 2).to(device),)


@torch.no_grad()
def predict(model, tensors, batch_size):
    model.eval()
    return torch.cat([model(*(x[i:i+batch_size] for x in tensors)).softmax(-1).cpu()
                      for i in range(0, len(tensors[0]), batch_size)])


def fit(name, seed, cfg, stats, train, val, dest, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = make_model(name).to(device)
    if name == "cnn":
        model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    bs = cfg["batch_size"]
    path = dest / f"{name}_{seed}"
    best, best_epoch = -1., None
    x, y = train
    vx, vy = val
    print(f"Training {name} / {seed} ({n_params:,} parameters)", flush=True)
    with path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lr", "train_loss", "val_accuracy", "seconds"])
        for epoch in range(1, cfg["epochs"] + 1):
            start = time.perf_counter()
            model.train()
            loss_sum = torch.zeros((), device=device)
            for idx in torch.randperm(len(y), generator=rng).split(bs):
                idx = idx.to(device)
                opt.zero_grad(set_to_none=True)
                scores = model(*(t[idx] for t in x))
                loss = F.cross_entropy(scores, y.index_select(0, idx))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                loss_sum += loss.detach() * len(idx)
            train_loss = loss_sum.item() / len(y)
            if not np.isfinite(train_loss):
                raise RuntimeError("Non-finite loss")
            acc = (predict(model, vx, bs).argmax(1) == vy).double().mean().item()
            if acc > best:
                best, best_epoch = acc, epoch
                torch.save({"name": name, "seed": seed, "epoch": epoch,
                            "state": model.state_dict(), "stats": stats,
                            "segments": cfg["segments"], "params": n_params,
                            "val_accuracy": acc}, path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path.with_suffix(".pt"))
            elapsed = time.perf_counter() - start
            writer.writerow([epoch, opt.param_groups[0]["lr"], train_loss, acc, round(elapsed, 4)])
            stream.flush()
            print(f"  {epoch:2d} loss={train_loss:.3f} val={acc:.3f} {elapsed:.1f}s", flush=True)
            sched.step()
    path.with_suffix(".done").write_text(str(best_epoch))


def restore(path, device):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    model = make_model(ck["name"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), ck


def train_all(cfg, cache, out, device):
    out = Path(out)
    dest = out / "checkpoints"
    dest.mkdir(parents=True, exist_ok=True)
    meta = {"config": cfg, "source": json.loads((cache / "source.json").read_text()),
            "training_code": {n: digest(Path(__file__).with_name(n)) for n in
                              ("models.py", "train.py")}}
    record = out / "run.json"
    if record.exists() and json.loads(record.read_text()) != meta:
        raise ValueError("Configuration, data or training code changed. Use another output folder.")
    record.write_text(json.dumps(meta, indent=2))
    env = out / "environment.json"
    if not env.exists():
        env.write_text(json.dumps(dict(python=platform.python_version(), torch=torch.__version__,
                                      device=str(device), threads=torch.get_num_threads(),
                                      platform=platform.platform()), indent=2))
    stats = statistics(cache)
    for name in cfg["models"]:
        with np.load(cache / "train_clean.npz") as tr, np.load(cache / "val_clean.npz") as va:
            train = tensorize(tr, stats, name in GRAPH_MODELS, device), torch.from_numpy(tr["y"]).to(device)
            val = tensorize(va, stats, name in GRAPH_MODELS, device), torch.from_numpy(va["y"])
        for seed in cfg["seeds"]:
            path = dest / f"{name}_{seed}"
            if path.with_suffix(".done").exists() and path.with_suffix(".pt").exists():
                continue
            fit(name, seed, cfg, stats, train, val, dest, device)
        del train, val
