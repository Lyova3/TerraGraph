"""Fast tests. No network, training runs or external test packages needed."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from terragraph.data import CLASSES, decode, digest, sha
from terragraph.metrics import paired_ci, scores, summarize
from terragraph.models import GRAPH_MODELS, MODELS, make_model, normalize
from terragraph.vision import adjacency, conditions, corrupt, graph, pack

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    def test_no_overlap_and_correct_counts(self):
        data = HERE / "data/pilot"
        with open(data / "split.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6000)
        for key in ("name", "sha256"):
            self.assertEqual(len({r[key] for r in rows}), len(rows))
        with ZipFile(data / "tiles.zip") as z:
            for r in rows:
                self.assertEqual(r["name"].split("/")[1], CLASSES[int(r["label"])])
                self.assertEqual(sha(z.read(r["name"])), r["sha256"])
        counts = Counter((r["split"], int(r["label"])) for r in rows)
        for label in range(10):
            for split, count in [("train", 400), ("val", 100), ("test", 100)]:
                self.assertEqual(counts[split, label], count)

    def test_all_corruptions_are_deterministic(self):
        x = decode(next((HERE / "examples").glob("*.jpg")).read_bytes())
        original = x.copy()
        self.assertEqual(len(set(conditions())), 22)
        for c in conditions():
            a = corrupt(x, c, "tile_1")
            self.assertEqual(a.shape, (64, 64, 3))
            self.assertEqual(a.dtype, np.uint8)
            np.testing.assert_array_equal(a, corrupt(x, c, "tile_1"))
        np.testing.assert_array_equal(original, x)
        self.assertFalse(np.array_equal(corrupt(x, "noise-1", "a"), corrupt(x, "noise-1", "b")))

    def test_graph_contract(self):
        x = decode((HERE / "examples/River_65.jpg").read_bytes())
        f, a, labels = graph(x)
        self.assertEqual(f.shape, (len(a), 9))
        self.assertTrue(np.all(a == a.T) and a.diagonal().all())
        self.assertTrue(np.isfinite(f).all())
        self.assertAlmostEqual(float(f[:, -1].sum()), 1., places=5)
        np.testing.assert_allclose(f[:, :3].T @ f[:, -1], x.mean((0, 1)) / 255., atol=1e-6)
        self.assertEqual(len(np.unique(labels)), len(a))

    def test_no_diagonal_neighbors(self):
        a = adjacency(np.array([[0, 1], [1, 2]]))
        self.assertFalse(a[0, 2])
        self.assertTrue(a[1, 0] and a[1, 2])


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        rng = np.random.default_rng(72)
        x, a = pack([(rng.standard_normal((k, 9)), np.eye(k, dtype=bool) |
                      np.eye(k, k, 1, dtype=bool) | np.eye(k, k, -1, dtype=bool)) for k in (5, 3)])
        self.x, self.a = torch.from_numpy(x), torch.from_numpy(a)

    def test_forward_and_finite_gradients(self):
        for n in MODELS:
            net = make_model(n)
            inputs = (self.x, self.a) if n in GRAPH_MODELS else (torch.rand(2, 3, 64, 64),)
            logits = net(*inputs)
            self.assertEqual(logits.shape, (2, 10))
            cross_entropy(logits, torch.tensor([0, 2])).backward()
            for p in net.parameters():
                self.assertTrue(torch.isfinite(p.grad).all(), n)

    def test_invariance_to_node_order_and_padding(self):
        perm = torch.tensor([2, 4, 3, 0, 1])
        for n in GRAPH_MODELS:
            net = make_model(n).eval()
            y = net(self.x, self.a)
            permuted = net(self.x[:, perm], self.a[:, perm][:, :, perm])
            unpadded = net(self.x[1:, :3], self.a[1:, :3, :3])
            torch.testing.assert_close(y, permuted, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(y[1:], unpadded, atol=1e-5, rtol=1e-5)

    def test_ablation_is_identity_adjacency(self):
        gcn, control = make_model("gcn"), make_model("no_edges")
        control.load_state_dict(gcn.state_dict())
        eye = torch.diag_embed(self.a.diagonal(dim1=1, dim2=2))
        torch.testing.assert_close(gcn(self.x, eye), control(self.x, self.a))
        self.assertFalse(torch.allclose(gcn(self.x, self.a), control(self.x, self.a)))

    def test_gcn_normalization(self):
        a = torch.tensor([[[1, 1, 0], [1, 1, 0], [0, 0, 0]]], dtype=torch.bool)
        torch.testing.assert_close(normalize(a), a.float() / 2)


class MetricTests(unittest.TestCase):
    def test_macro_f1(self):
        accuracy, f1, cm = scores(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 1]), 2)
        self.assertEqual(accuracy, .75)
        self.assertAlmostEqual(f1, (.8 + 2/3) / 2)
        self.assertEqual(cm.tolist(), [[2, 0], [1, 1]])

    def test_pairing_and_units(self):
        y = np.array([0, 1])
        p = np.array([[[[0, 1], [1, 1]]], [[[0, 1], [0, 0]]]])
        rows, s = summarize(y, p, ["gcn", "no_edges"], [4], ["clean", "noise-1"])
        self.assertEqual(len(rows), 4)
        self.assertEqual(s["models"]["gcn"]["drop_pp"], 50.)
        self.assertEqual(s["contrasts"]["gcn-no_edges"]["corrupted"]["delta"], 0.)
        self.assertEqual(paired_ci(np.ones(3)), dict(delta=1., low=1., high=1.))


class RecordedRunTests(unittest.TestCase):
    def test_pilot_source_matches(self):
        info = json.loads((HERE / "results/pilot/run.json").read_text())
        self.assertEqual(info["config"], json.loads((HERE / "configs/pilot.json").read_text()))
        for key, filename in (("tiles", "tiles.zip"), ("split", "split.csv")):
            self.assertEqual(info["source"][key], digest(HERE / "data/pilot" / filename))
        for name, expected in info["training_code"].items():
            self.assertEqual(expected, digest(HERE / "terragraph" / name))
        for name, expected in zip(["vision.py", "prepare.py", "data.py"], info["source"]["code"]):
            self.assertEqual(expected, digest(HERE / "terragraph" / name))

    def test_every_checkpoint_reproduces_the_example(self):
        from terragraph.infer import infer
        path = HERE / "results/pilot"
        tile = HERE / "examples/River_65.jpg"
        with np.load(path / "predictions.npz") as d:
            idx = d["names"].tolist().index("2750/River/River_65.jpg")
            for i, name in enumerate(d["models"]):
                scores = infer(tile, path / "checkpoints" / f"{name}_13.pt")
                np.testing.assert_allclose([scores[c] for c in CLASSES],
                                           d["probabilities"][i, 0, 0, idx], atol=2e-5)

    def test_saved_scores(self):
        path = HERE / "results/pilot"
        saved = json.loads((path / "summary.json").read_text())
        with np.load(path / "predictions.npz") as d:
            p = d["probabilities"]
            self.assertEqual(p.shape, (5, 1, 22, 1000, 10))
            np.testing.assert_allclose(p.sum(-1), 1., atol=1e-6)
            for model, model_p in zip(d["models"], p):
                acc = (model_p.argmax(-1) == d["labels"]).mean((0, 2))
                self.assertAlmostEqual(acc[0], saved["models"][model]["clean"])
                self.assertAlmostEqual(acc[1:].mean(), saved["models"][model]["corrupted"])


if __name__ == "__main__":
    unittest.main()
