"""Run from the project root with python -m terragraph."""
import argparse
import json
from pathlib import Path


def compute_options(p):
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    p.add_argument("--workers", type=int, default=0, help="SLIC worker processes, 0 for sequential")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="prepare, fit, test and build an offline report")
    run.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    run.add_argument("--out", type=Path, default=Path("runs/local"))
    compute_options(run)
    test = commands.add_parser("evaluate", help="repeat the test sweep from saved checkpoints")
    test.add_argument("--out", type=Path, required=True)
    compute_options(test)
    single = commands.add_parser("predict", help="classify a 64x64 RGB image")
    single.add_argument("image", type=Path)
    single.add_argument("--checkpoint", default="results/pilot/checkpoints/cnn_13.pt")
    rep = commands.add_parser("report", help="rebuild scores and HTML from stored probabilities")
    rep.add_argument("--out", type=Path, required=True)
    data = commands.add_parser("dataset", help="rebuild dataset from the pinned EuroSAT archive")
    data.add_argument("--archive", type=Path, default=Path("data/EuroSAT.zip"))
    data.add_argument("--dest", type=Path, required=True)
    data.add_argument("--full", action="store_true")
    args = p.parse_args()
    if args.command == "dataset":
        from .data import build
        if (args.dest / "split.csv").exists() or (args.dest / "tiles.zip").exists():
            p.error("Choose an empty destination.")
        return build(args.archive, args.dest, args.full)
    if args.command == "predict":
        import torch
        from .infer import infer
        torch.set_num_threads(1)
        print(json.dumps(infer(args.image, args.checkpoint), indent=2))
        return
    from .evaluate import evaluate, export
    from .report import report
    if args.command == "report":
        export(args.out)
        return report(args.out)
    import torch
    from .prepare import make_cache
    from .train import train_all
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Choose --device cpu.")
    if args.workers < 0 or args.threads < 1:
        p.error("Workers must be nonnegative and threads must be positive.")
    torch.set_num_threads(args.threads)
    cfg = (json.loads(args.config.read_text()) if args.command == "run" else
           json.loads((args.out / "run.json").read_text())["config"])
    from .models import MODELS
    from .vision import KINDS, LEVELS
    for k, allowed in [("models", MODELS), ("seeds", None), ("kinds", KINDS), ("levels", LEVELS)]:
        vals = cfg[k]
        if not vals or len(set(vals)) != len(vals) or (allowed and not set(vals) <= set(allowed)):
            p.error(f"Check {k} in your config.")
    if min(cfg["epochs"], cfg["batch_size"], cfg["segments"], cfg["lr"]) <= 0:
        p.error("epochs, batch_size, segments and lr must be positive.")
    cache = make_cache(cfg, args.workers)
    if args.command == "run":
        train_all(cfg, cache, args.out, args.device)
    evaluate(cache, args.out, args.device)
    report(args.out)


if __name__ == "__main__":
    main()
