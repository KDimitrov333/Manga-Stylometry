import importlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def _install_stub(name: str, attrs: dict | None = None) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in (attrs or {}).items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


def _load_evaluate_baseline():
    """Import src/evaluate_baseline.py, stubbing optional heavy deps only if absent."""
    try:
        return importlib.import_module("evaluate_baseline")
    except ModuleNotFoundError:
        if "numpy" not in sys.modules:
            class _FakeRow(list):
                def sum(self):
                    return sum(self)

            class _FakeMatrix:
                def __init__(self, rows, cols):
                    self._data = [_FakeRow([0] * cols) for _ in range(rows)]

                def __len__(self):
                    return len(self._data)

                def __iter__(self):
                    return iter(self._data)

                def __getitem__(self, key):
                    if isinstance(key, tuple):
                        r, c = key
                        if isinstance(r, slice):
                            return _FakeRow(row[c] for row in self._data[r])
                        return self._data[r][c]
                    return self._data[key]

                def max(self):
                    return max((v for row in self._data for v in row), default=0)

            _install_stub("numpy", {"zeros": lambda shape, dtype=int: _FakeMatrix(shape[0], shape[1])})
        if "cv2" not in sys.modules:
            _install_stub("cv2", {"GaussianBlur": lambda img, ksize, sigma: img})
        if "torch" not in sys.modules:
            class _NoGrad:
                def __enter__(self):
                    return None

                def __exit__(self, *args):
                    return False

            nn_mod = _install_stub("torch.nn", {"Conv2d": object, "Linear": object})
            _install_stub(
                "torch",
                {
                    "nn": nn_mod,
                    "no_grad": _NoGrad,
                    "load": lambda *args, **kwargs: {},
                    "device": lambda name: name,
                },
            )
            _install_stub("torch.utils")
            _install_stub("torch.utils.data", {"DataLoader": object, "Subset": object})
        if "torchvision" not in sys.modules:
            tv = _install_stub("torchvision")
            datasets = _install_stub("torchvision.datasets", {"ImageFolder": object})
            transforms = _install_stub(
                "torchvision.transforms",
                {
                    "Compose": lambda items: items,
                    "Grayscale": lambda **kwargs: None,
                    "ToTensor": lambda: None,
                    "Normalize": lambda **kwargs: None,
                },
            )
            models = _install_stub("torchvision.models", {"resnet18": object})
            tv.datasets = datasets
            tv.transforms = transforms
            tv.models = models
        if "PIL" not in sys.modules:
            pil = _install_stub("PIL")
            img_mod = _install_stub("PIL.Image", {"fromarray": lambda arr: arr})
            pil.Image = img_mod
        if "matplotlib" not in sys.modules:
            class _FakeAxes:
                def __init__(self):
                    self.images = [None]

                def __getattr__(self, name):
                    return lambda *args, **kwargs: None

            mpl = _install_stub("matplotlib", {"use": lambda backend: None})
            plt = _install_stub(
                "matplotlib.pyplot",
                {
                    "subplots": lambda *args, **kwargs: (object(), _FakeAxes()),
                    "colorbar": lambda *args, **kwargs: None,
                    "tight_layout": lambda *args, **kwargs: None,
                    "savefig": lambda path, *args, **kwargs: Path(path).write_bytes(b""),
                    "close": lambda *args, **kwargs: None,
                },
            )
            mpl.pyplot = plt
        return importlib.import_module("evaluate_baseline")


evaluate_baseline = _load_evaluate_baseline()


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    def to(self, device):
        return self

    def __len__(self):
        return len(self._data)

    def size(self, dim=0):
        return len(self._data)

    def max(self, dim=1):
        preds = [row.index(max(row)) for row in self._data]
        return None, _FakeTensor(preds)

    def eq(self, other):
        matches = [int(a == b) for a, b in zip(self._data, other._data)]
        return _FakeTensor(matches)

    def sum(self):
        return self

    def item(self):
        if isinstance(self._data, list):
            return sum(self._data)
        return self._data

    def __iter__(self):
        for val in self._data:
            yield _FakeTensor(val)


class _DummyModel:
    def __init__(self, logits_by_batch):
        self._logits = list(logits_by_batch)
        self._idx = 0

    def __call__(self, inputs):
        out = self._logits[self._idx]
        self._idx += 1
        return _FakeTensor(out)


class TestEvaluateBaseline(unittest.TestCase):
    def test_compute_class_metrics_normal(self):
        matrix = [
            [8, 2],
            [1, 9],
        ]
        metrics = evaluate_baseline.compute_class_metrics(matrix)
        self.assertEqual(len(metrics), 2)
        p0, r0 = metrics[0]
        p1, r1 = metrics[1]
        self.assertAlmostEqual(p0, 100.0 * 8 / 9)
        self.assertAlmostEqual(r0, 100.0 * 8 / 10)
        self.assertAlmostEqual(p1, 100.0 * 9 / 11)
        self.assertAlmostEqual(r1, 100.0 * 9 / 10)

    def test_compute_class_metrics_zero_row_and_zero_column(self):
        # Class 1 has zero true samples (zero row) and zero predictions (zero col)
        # Class 2 has zero true samples (zero row) but 1 false prediction
        # Class 0 has 2 true samples, 1 correct, 1 predicted as class 2
        matrix = [
            [1, 0, 1],
            [0, 0, 0],
            [0, 0, 0],
        ]
        metrics = evaluate_baseline.compute_class_metrics(matrix)
        self.assertAlmostEqual(metrics[0][0], 100.0)
        self.assertAlmostEqual(metrics[0][1], 50.0)
        self.assertEqual(metrics[1], (0.0, 0.0))
        self.assertEqual(metrics[2], (0.0, 0.0))

    def test_compute_class_metrics_all_zeros(self):
        matrix = [
            [0, 0],
            [0, 0],
        ]
        self.assertEqual(
            evaluate_baseline.compute_class_metrics(matrix),
            [(0.0, 0.0), (0.0, 0.0)],
        )

    def test_run_confusion_matrix_handles_missing_class_without_nan(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            batch = (_FakeTensor([[1.0, 0.0], [1.0, 0.0]]), _FakeTensor([0, 0]))
            model = _DummyModel([[[5.0, 1.0], [4.0, 0.0]]])
            buf = io.StringIO()
            with redirect_stdout(buf):
                evaluate_baseline.run_confusion_matrix(model, [batch], ["a", "b"], "cpu", tmpdir)
            output = buf.getvalue()
            self.assertNotIn("nan", output.lower())
            self.assertIn("b: Precision=0.0%, Recall=0.0%", output)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "confusion_matrix_resnet18.png")))

    def test_gaussian_blur_rejects_negative_sigma(self):
        with self.assertRaises(ValueError):
            evaluate_baseline.GaussianBlur(-1)
        with self.assertRaises(ValueError):
            evaluate_baseline.GaussianBlur(-0.5)

    def test_gaussian_blur_zero_sigma_passthrough(self):
        sentinel = object()
        blur = evaluate_baseline.GaussianBlur(0)
        self.assertIs(blur(sentinel), sentinel)

    def test_run_ablation_guards_empty_loader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_dataset = types.SimpleNamespace(root=tmpdir)
            model = _DummyModel([])
            with (
                mock.patch.object(
                    evaluate_baseline.torchvision.datasets, "ImageFolder", return_value=fake_dataset
                ),
                mock.patch.object(evaluate_baseline, "Subset", side_effect=lambda ds, idx: idx),
                mock.patch.object(evaluate_baseline, "DataLoader", return_value=[]),
            ):
                evaluate_baseline.run_ablation(model, fake_dataset, [], ["a", "b"], "cpu", tmpdir)

            json_path = os.path.join(tmpdir, "ablation_resnet18.json")
            png_path = os.path.join(tmpdir, "ablation_resnet18.png")
            self.assertTrue(os.path.exists(json_path))
            self.assertTrue(os.path.exists(png_path))
            with open(json_path) as f:
                data = json.load(f)
            self.assertTrue(all(val == 0.0 for val in data.values()))


if __name__ == "__main__":
    unittest.main()
