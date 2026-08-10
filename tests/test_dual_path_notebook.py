import unittest
from pathlib import Path

import nbformat


class DualPathNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        notebook_path = root / "actguard.ipynb"
        if not notebook_path.is_file():
            raise unittest.SkipTest(
                "Legacy Gemini notebook is not part of the v5 retraining release"
            )
        notebook = nbformat.read(notebook_path, as_version=4)
        cls.code = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )

    def test_gemini_path_keeps_original_detector_scores(self):
        self.assertIn("baseline_scores = predict_risk_scores", self.code)
        self.assertIn("merge_max_scores(baseline_scores, enriched_scores)", self.code)

    def test_gemini_path_resolves_all_action_candidates(self):
        self.assertIn("resolve_conservative_policy(", self.code)
        self.assertIn('"policy_resolution": resolution', self.code)


if __name__ == "__main__":
    unittest.main()
