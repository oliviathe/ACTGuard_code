import json
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from guard_core import ALL_LABELS
from smoke_model_utils import HashedBoWClassifier, load_model


class SmokeModelLoadTests(unittest.TestCase):
    @contextmanager
    def model_directory(self):
        model_dir = Path("tmp") / f"test_smoke_model_utils_{uuid4().hex}"
        model_dir.mkdir(parents=True)
        try:
            yield model_dir
        finally:
            for path in model_dir.iterdir():
                path.unlink()
            model_dir.rmdir()

    def metadata(self):
        return {
            "feature_dim": 16,
            "labels": list(ALL_LABELS),
        }

    def test_load_model_uses_weights_only_and_preserves_label_identity(self):
        with self.model_directory() as model_dir:
            (model_dir / "metadata.json").write_text(
                json.dumps(self.metadata()), encoding="utf-8"
            )
            state = HashedBoWClassifier(16, len(ALL_LABELS)).state_dict()
            with patch("smoke_model_utils.torch.load", return_value=state) as mocked:
                model, metadata = load_model(model_dir)

            mocked.assert_called_once_with(
                model_dir / "model.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(metadata["labels"], ALL_LABELS)
            self.assertFalse(model.training)

    def test_load_model_rejects_changed_label_order(self):
        with self.model_directory() as model_dir:
            metadata = self.metadata()
            metadata["labels"] = list(reversed(ALL_LABELS))
            (model_dir / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "exactly match"):
                load_model(model_dir)


if __name__ == "__main__":
    unittest.main()
