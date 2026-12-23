"""Image interventions and SLIC region adjacency graphs. RGB input is uint8 HWC."""
import io
import hashlib

import numpy as np
from PIL import Image, ImageFilter
from skimage.segmentation import slic

SIZE = 64
KINDS = ("resolution", "noise", "blur", "occlusion", "haze", "darkness", "jpeg")
LEVELS = (1, 2, 3)
AXIS = np.arange(SIZE, dtype=np.float64) / (SIZE - 1)
YY, XX = np.meshgrid(AXIS, AXIS, indexing="ij")


def conditions(kinds=KINDS, levels=LEVELS):
    yield "clean"
    for kind in kinds:
        for level in levels:
            yield f"{kind}-{level}"


def corrupt(rgb, condition, key):
    """Same draw/location at all severities for a given tile and intervention."""
    if condition == "clean":
        return rgb
    kind, level = condition.rsplit("-", 1)
    j = int(level) - 1
    if j not in range(3) or kind not in KINDS:
        raise ValueError(condition)
    seed = hashlib.sha256(f"tg/{kind}/{key}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "big"))
    im = Image.fromarray(rgb)
    if kind == "resolution":
        n = [32, 16, 8][j]
        return np.asarray(im.resize((n, n), Image.Resampling.BOX)
                          .resize(im.size, Image.Resampling.BILINEAR))
    if kind == "blur":
        return np.asarray(im.filter(ImageFilter.GaussianBlur([.7, 1.4, 2.1][j])))
    if kind == "noise":
        x = rgb + rng.normal(size=rgb.shape) * [4, 10, 20][j]
    elif kind == "occlusion":
        x = rgb.copy()
        cy, cx = rng.integers(16, 49, size=2)
        r = [8, 12, 16][j]
        x[cy-r:cy+r, cx-r:cx+r] = 128
    elif kind == "haze":
        x = rgb + (255. - rgb) * [.05, .12, .24][j]
    elif kind == "darkness":
        x = rgb * [.9, .75, .6][j]
    else:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=[40, 20, 8][j])
        buf.seek(0)
        with Image.open(buf) as decoded:
            return np.asarray(decoded.convert("RGB"))
    return np.rint(np.clip(x, 0, 255)).astype(np.uint8)


def adjacency(labels):
    """Undirected, 4-connected, unweighted. Self-loops only for real nodes."""
    n = int(labels.max()) + 1
    a = np.eye(n, dtype=bool)
    for grid in (labels, labels.T):
        a[grid[1:], grid[:-1]] = True
    return a | a.T


def graph(rgb, segments=36):
    """Node order has no semantics. Return features, adjacency and pixel labels."""
    labels = slic(rgb, n_segments=segments, compactness=12., sigma=.5, max_num_iter=6,
                  start_label=0, convert2lab=True, enforce_connectivity=True, channel_axis=-1)
    idx = labels.ravel()
    count = np.bincount(idx)

    def avg(v):
        return np.bincount(idx, weights=v.ravel()) / count

    channels = rgb.astype(np.float64).transpose(2, 0, 1) / 255
    mu = [avg(c) for c in channels]
    sd = [np.sqrt(np.maximum(0, avg(c * c) - m * m)) for c, m in zip(channels, mu)]
    features = np.stack([*mu, *sd, avg(XX), avg(YY), count / idx.size], axis=1)
    return features.astype(np.float32), adjacency(labels), labels


def pack(graphs):
    """Zero pad a list of (features, adjacency) tuples within a split."""
    size = max(len(x) for x, a in graphs)
    xpad = np.zeros((len(graphs), size, 9), dtype=np.float32)
    edges = np.zeros((len(graphs), size, size), dtype=bool)
    for i, (x, a) in enumerate(graphs):
        n = len(x)
        xpad[i, :n], edges[i, :n, :n] = x, a
    return xpad, edges
