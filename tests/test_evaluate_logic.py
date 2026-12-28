import importlib
import json
import sys
import tempfile
import types
import unittest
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


def _load_evaluate():
    """Import src/evaluate.py, stubbing optional heavy dependencies only if absent."""
    try:
        return importlib.import_module("evaluate")
    except ModuleNotFoundError:
        if "numpy" not in sys.modules:
            class _FakeMatrix:
                def __init__(self, rows, cols):
                    self._data = [[0] * cols for _ in range(rows)]

                def __len__(self):
                    return len(self._data)

                def __iter__(self):
                    return iter(self._data)

                def __getitem__(self, key):
                    if isinstance(key, tuple):
                        r, c = key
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

            _install_stub(
                "torch",
                {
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
            tv.datasets = datasets
            tv.transforms = transforms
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
        if "model" not in sys.modules:
            _install_stub("model", {"MangaCNN": object, "MangaResNet": object})
        return importlib.import_module("evaluate")


evaluate = _load_evaluate()
_HAS_REAL_NUMPY = isinstance(getattr(evaluate.np, "ndarray", None), type)
_HAS_REAL_TORCH = isinstance(getattr(evaluate.torch, "Tensor", None), type)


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
        self.loaded_state = None
        self.eval_called = False

    def __call__(self, inputs):
        out = self._logits[self._idx]
        self._idx += 1
        return _FakeTensor(out)

    def to(self, device):
        return self

    def load_state_dict(self, state):
        self.loaded_state = state

    def eval(self):
        self.eval_called = True


class TestEvaluateLogic(unittest.TestCase):
    def test_compute_class_metrics_normal(self):
        matrix = [
            [8, 2],
            [1, 9],
        ]
        metrics = evaluate.compute_class_metrics(matrix)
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
        metrics = evaluate.compute_class_metrics(matrix)
        self.assertAlmostEqual(metrics[0][0], 100.0)
        self.assertAlmostEqual(metrics[0][1], 50.0)
        self.assertEqual(metrics[1], (0.0, 0.0))
        self.assertEqual(metrics[2], (0.0, 0.0))

    def test_compute_class_metrics_all_zeros(self):
        matrix = [
            [0, 0],
            [0, 0],
        ]
        self.assertEqual(evaluate.compute_class_metrics(matrix), [(0.0, 0.0), (0.0, 0.0)])

    def test_gaussian_blur_rejects_negative_sigma(self):
        with self.assertRaises(ValueError):
            evaluate.GaussianBlur(-1)
        with self.assertRaises(ValueError):
            evaluate.GaussianBlur(-0.5)

    def test_gaussian_blur_zero_sigma_passthrough(self):
        sentinel = object()
        blur = evaluate.GaussianBlur(0)
        self.assertIs(blur(sentinel), sentinel)

    def test_load_model_strips_only_prefix(self):
        raw_state = {
            "_orig_mod.conv.weight": "w1",
            "layer._orig_mod.bias": "b1",
        }
        dummy = _DummyModel([])
        with (
            mock.patch.object(evaluate.torch, "load", return_value=raw_state),
            mock.patch.object(evaluate, "MangaCNN", return_value=dummy),
        ):
            model = evaluate.load_model("fake.pth", num_classes=2, model_type="cnn", device="cpu")
        self.assertIs(model, dummy)
        self.assertEqual(
            dummy.loaded_state,
            {
                "conv.weight": "w1",
                "layer._orig_mod.bias": "b1",
            },
        )
        self.assertTrue(dummy.eval_called)

    def test_save_confusion_matrix_uses_tag_filename(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            matrix = np.array([[5, 1], [0, 4]], dtype=int)
            for tag in ("cnn_chapter", "fft_cnn_series"):
                out_path = Path(tmpdir) / f"cm_{tag}.png"
                evaluate.save_confusion_matrix(matrix, ["a", "b"], out_path, title=tag)
                self.assertTrue(out_path.exists())

    def test_run_ablation_curve_guards_empty_loader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_dataset = types.SimpleNamespace(root=tmpdir)
            model = _DummyModel([])
            with (
                mock.patch.object(evaluate.torchvision.datasets, "ImageFolder", return_value=fake_dataset),
                mock.patch.object(evaluate, "Subset", side_effect=lambda ds, idx: idx),
                mock.patch.object(evaluate, "DataLoader", return_value=[]),
            ):
                res = evaluate.run_ablation_curve(
                    model, tmpdir, [], ["a", "b"], evaluate.torch.device("cpu"), sigmas=[0, 2]
                )
            self.assertEqual(res, {"0": 0.0, "2": 0.0})

    def test_run_ablation_curve_empty_sigmas_returns_empty_dict(self):
        model = _DummyModel([])
        with mock.patch.object(
            evaluate.torchvision.datasets, "ImageFolder", side_effect=AssertionError("should not be called")
        ):
            res = evaluate.run_ablation_curve(
                model, "unused", [], ["a", "b"], evaluate.torch.device("cpu"), sigmas=[]
            )
        self.assertEqual(res, {})

    def test_gaussian_blur_rejects_nonfinite_sigma(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                evaluate.GaussianBlur(bad)

    @unittest.skipUnless(_HAS_REAL_NUMPY and _HAS_REAL_TORCH, "requires real numpy and torch")
    def test_infer_subset_empty_indices(self):
        fake_dataset = types.SimpleNamespace(classes=["a", "b", "c"], samples=[])
        model = _DummyModel([])
        probs, labels, filepaths = evaluate.infer_subset(model, fake_dataset, [], evaluate.torch.device("cpu"))
        self.assertEqual(probs.shape, (0, 3))
        self.assertEqual(probs.dtype, evaluate.np.float32)
        self.assertEqual(labels.shape, (0,))
        self.assertEqual(labels.dtype, evaluate.np.int64)
        self.assertEqual(filepaths, [])

    @unittest.skipUnless(_HAS_REAL_NUMPY and _HAS_REAL_TORCH, "requires real numpy and torch")
    def test_main_empty_labels_sets_patch_acc_zero(self):
        np = evaluate.np
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "data").mkdir()
            (root / "data" / "splits_v2_chapter.json").write_text(json.dumps({"test": []}))
            fake_dataset = types.SimpleNamespace(classes=["a", "b"], samples=[], targets=[])
            fake_probs = np.empty((0, 2), dtype=np.float32)
            fake_labels = np.empty((0,), dtype=np.int64)
            fake_file = str(root / "src" / "evaluate.py")
            argv = ["evaluate.py", "--model", "cnn", "--checkpoint", "fake.safetensors", "--tag", "empty_test"]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(evaluate, "__file__", fake_file),
                mock.patch.object(evaluate.torchvision.datasets, "ImageFolder", return_value=fake_dataset),
                mock.patch.object(evaluate, "load_model", return_value=_DummyModel([])),
                mock.patch.object(evaluate, "infer_subset", return_value=(fake_probs, fake_labels, [])),
                mock.patch.object(evaluate, "save_confusion_matrix"),
            ):
                evaluate.main()
            payload = json.loads((root / "results" / "eval_empty_test.json").read_text())
            self.assertEqual(payload["patch_acc"], 0.0)
            self.assertEqual(payload["patch_macro_f1"], 0.0)
            self.assertEqual(payload["ece_pct"], 0.0)
            self.assertEqual(payload["test_patches"], 0)

    @unittest.skipUnless(_HAS_REAL_NUMPY, "requires real numpy")
    def test_compute_ece_validation_and_empty(self):
        np = evaluate.np
        valid_probs = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float64)
        valid_labels = np.array([0, 1], dtype=np.int64)
        for bad_bins in (0, -1, -5):
            with self.assertRaises(ValueError):
                evaluate.compute_ece(valid_probs, valid_labels, n_bins=bad_bins)
        with self.assertRaises(ValueError):
            evaluate.compute_ece(np.array([0.9, 0.1]), valid_labels)
        with self.assertRaises(ValueError):
            evaluate.compute_ece(np.empty((2, 0)), valid_labels)
        with self.assertRaises(ValueError):
            evaluate.compute_ece(valid_probs, np.array([0]))
        with self.assertRaises(ValueError):
            evaluate.compute_ece(valid_probs, np.array([[0], [1]]))
        self.assertEqual(
            evaluate.compute_ece(np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.int64)),
            0.0,
        )
        # Valid-input ECE value check: |1.0 - 0.85| * 100 = 15.0%
        self.assertEqual(evaluate.compute_ece(valid_probs, valid_labels, n_bins=10), 15.0)

    @unittest.skipUnless(_HAS_REAL_NUMPY, "requires real numpy")
    def test_aggregate_page_predictions_validation_and_tiebreak(self):
        np = evaluate.np
        fps = ["root/A/S1_1_001_r00_c00.png", "root/A/S1_1_001_r00_c01.png"]
        probs = np.array([[0.1, 0.2, 0.7], [0.1, 0.7, 0.2]], dtype=np.float64)
        labels = np.array([1, 1], dtype=np.int64)

        # Length mismatch rejected via strict zip
        with self.assertRaises(ValueError):
            evaluate.aggregate_page_predictions(fps[:1], probs, labels)
        with self.assertRaises(ValueError):
            evaluate.aggregate_page_predictions(fps, probs, labels[:1])

        # Conflicting labels on same page rejected
        with self.assertRaises(ValueError):
            evaluate.aggregate_page_predictions(fps, probs, np.array([0, 1], dtype=np.int64))

        # Majority-vote tie between class 2 (inserted first) and class 1 chooses smallest index (1)
        agg = evaluate.aggregate_page_predictions(fps, probs, labels)
        self.assertEqual(agg["pages"], 1)
        self.assertEqual(agg["majority_acc"], 100.0)


if __name__ == "__main__":
    unittest.main()
