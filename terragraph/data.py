"""Deterministic EuroSAT selection, download, and manifest verification."""
import csv
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake")
URL = ("https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
       "c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip")
DIGEST = "8ebea626349354c5328b142b96d0430e647051f26efc2dc974c843f25ecf70bd"
SPLITS = ("train", "val", "test")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(path):
    """Use a local archive if supplied, otherwise download the known TorchGeo version."""
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        if digest(tmp) != DIGEST:
            tmp.unlink()
            raise ValueError("Unexpected EuroSAT archive. Check the URL and network.")
        tmp.replace(path)
    if digest(path) != DIGEST:
        raise ValueError(f"{path} differs from the pinned RGB archive.")
    return path


def build(source, dest, full=False):
    """Choose by stable hash within class. Never extract untrusted archive paths."""
    source = fetch(source)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    seen = set()
    with zipfile.ZipFile(source) as z, zipfile.ZipFile(dest / "tiles.zip", "w") as out,             open(dest / "split.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "label", "split", "sha256"])
        for label, cls in enumerate(CLASSES):
            keys = sorted((k for k in z.namelist() if k.startswith(f"2750/{cls}/")
                           and k.endswith(".jpg")), key=lambda k: sha(("tg1/" + k).encode()))
            n = len(keys) if full else 600
            a, b = (int(n * .7), int(n * .85)) if full else (400, 500)
            for i, name in enumerate(keys[:n]):
                raw = z.read(name)
                key = sha(raw)
                if key in seen:
                    raise ValueError(f"Duplicate image file {name}")
                seen.add(key)
                out.writestr(zipfile.ZipInfo(name), raw)
                writer.writerow([name, label, "train" if i < a else "val" if i < b else "test", key])
    print(f"Wrote {len(seen)} RGB tiles to {dest}")


def decode(raw):
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR))


def load(root):
    root = Path(root)
    with open(root / "split.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    groups = {s: [] for s in SPLITS}
    seen = set()
    with zipfile.ZipFile(root / "tiles.zip") as z:
        for r in rows:
            raw = z.read(r["name"])
            label = int(r["label"])
            if sha(raw) != r["sha256"] or r["sha256"] in seen:
                raise ValueError("Changed or repeated image: " + r["name"])
            if not 0 <= label < len(CLASSES) or r["name"].split("/")[1] != CLASSES[label]:
                raise ValueError("Invalid class in manifest")
            seen.add(r["sha256"])
            groups[r["split"]].append((r["name"], label, decode(raw)))
    return groups
