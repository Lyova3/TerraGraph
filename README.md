# TerraGraph

**Do adjacent image regions improve satellite scene classification when the image changes?**

TerraGraph compares a compact CNN, a Vision Transformer, a graph convolutional network (GCN), a graph attention network (GAT) and a matched GCN without inter-region edges. All five see the same 6,000-tile EuroSAT RGB split. Each altered test image is segmented again before graph inference. The project is an independent pilot inspired by research on remote sensing robustness.

**Start without installing anything.** Extract the complete project and open [the interactive report](results/pilot/index.html) in a web browser. It contains all its assets. Change a degradation and severity, inspect class recall, then select an example and toggle its graph. Use the first three test images per class to explore individual errors. Also see [the results note](docs/results.md), [method details](docs/methods.md) and [data card](data/README.md).

**Pilot finding.** The no-edge model led on clean tiles (80.7%). ViT led across synthetic changes (57.8%). The edge comparison depended heavily on the gray square occlusion test. See the paired analysis in the results note before generalizing.

## Reproduce

Run from the directory containing this README. Tested with Python 3.12 and PyTorch 2.6.0+cpu on Linux. A network connection is needed for initial package installation. No data download, API key or GPU is required for the included pilot. Use a 64-bit Python 3.12 environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for activation. On Linux or Windows, optionally run the following **before** the requirements install to use CPU-only PyTorch and avoid large GPU dependencies.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

### Check the project

```bash
python -m unittest discover -s tests -v
python -m terragraph predict examples/River_65.jpg --checkpoint results/pilot/checkpoints/gcn_13.pt
python -m terragraph.inspect_results gcn no_edges
python -m terragraph.inspect_results gcn no_edges --condition noise-2
python -m terragraph.sensitivity
```

The predictor prints all ten softmax scores, ordered from highest to lowest. Supply a comparable 64×64 RGB satellite tile. Other images will be resized, and scores for unrelated photos have no established meaning. The inspection commands read the saved probability file, so they can run with just NumPy.

### Fit, test and export

```bash
python -m terragraph run --config configs/quick.json --out runs/quick
python -m terragraph run --config configs/pilot.json --out runs/local
```

The quick smoke run trains all five models for one epoch on 80 images, then scores 30 test images under three conditions including clean. Ignore its accuracy. The pilot trains for 12 epochs and evaluates the clean set and 21 test alterations. Open `runs/local/index.html` when it finishes. The included run stays in `results/pilot/`.

- CPU defaults to one training thread and sequential preprocessing. Try `--workers 2 --threads 2` on a suitable laptop. Workers prepare region graphs in separate processes. Set workers to 0 for debugging. If a compatible CUDA build and GPU are installed, add `--device cuda`. Numeric results can differ by implementation and hardware.
- The first pilot run builds a local cache of roughly 400 MB. Keep at least 1 GB free beyond the installed Python environment. Later runs share compatible caches. Removing `.cache/` is safe between runs.
- A completed model has a `.done` marker. Repeating a command with exactly the same configuration can reuse completed fits. An interrupted individual fit restarts at epoch one. Use a fresh `--out` path when changing any experimental setting or rerunning from scratch. Avoid concurrent writes to the same cache or output.
- To repeat only evaluation, use `python -m terragraph evaluate --out runs/local`. This regenerates predictions and the report. To rebuild the summaries and report only, use `python -m terragraph report --out runs/local`. Paths are relative to the project root. Evaluation checks source data and preprocessing versions.
- The ZIP's five checkpoint files are for inference, with normalization parameters and validation metadata. They do not include optimizer state. The provided runs use an unmodified copy of the project source.

### Further experiments

```bash
python -m terragraph run --config configs/repeat.json --out runs/repeat
python -m terragraph run --config configs/fine_regions.json --out runs/fine
```

The first command uses training seeds 13, 37 and 73 on the same split. The second changes the target from 36 to 64 SLIC regions for the graph models. To run a larger separate experiment with all 27,000 source tiles, use the following commands. These need more time, RAM and disk space. The full split differs from the pilot.

```bash
python -m terragraph dataset --full --dest data/full
python -m terragraph run --config configs/full.json --out runs/full
```

These are proposed follow-ups. The distributed pilot contains one training seed. A test-tile bootstrap cannot measure seed variability.

## Source map

- `terragraph/data.py` selects the split and checks file hashes. `vision.py` implements corruptions, SLIC features and adjacency. `prepare.py` caches the exact model inputs.
- `models.py` implements convolution, self-attention and dense masked graph layers in PyTorch. The no-edge control retains region statistics and self-loops. No PyTorch Geometric installation is needed.
- `train.py` computes clean train statistics, fits networks with AdamW, and saves validation winners. `evaluate.py` collects test probabilities. `metrics.py` computes accuracy, macro-F1, accuracy drop and paired intervals.
- `report.py` and `dashboard.html` assemble the standalone HTML. `infer.py` classifies individual images. `inspect_results.py` counts paired wins and losses directly from stored probabilities.
- `tests/test_pipeline.py` exercises data integrity, graph construction, invariance, gradients, metrics, and the saved pilot.

## Optional container

The Dockerfile targets Linux CPU use. From the project root on a POSIX shell, run:

```bash
docker build -t terragraph .
mkdir -p runs
docker run --rm -v "$PWD/runs:/project/runs" terragraph run --config configs/quick.json --out runs/docker
```

## Scope and credit

This is a small RGB experiment with synthetic image changes. It cannot establish robustness in unseen countries or on other sensors. The models have different parameter counts and feature engineering. Only the GCN and its no-edge counterpart form a matched architectural ablation.

[EuroSAT](https://github.com/phelber/EuroSAT) by Helber et al. is included under its [MIT license](data/EuroSAT-LICENSE.txt). Contains Copernicus Sentinel data processed by the EuroSAT authors. Modified views and overlays contain modified Copernicus Sentinel data. See [references](docs/references.md). There is no affiliation with or endorsement by the dataset authors or YerevaNN.
