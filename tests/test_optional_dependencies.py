import unittest
from pathlib import Path


class OptionalDependencyTests(unittest.TestCase):
    def test_gemini_packages_are_opt_in(self):
        defaults = "\n".join(
            Path(name).read_text(encoding="utf-8")
            for name in ("requirements.txt", "requirements-colab.txt")
        )
        optional = Path("requirements-gemini.txt").read_text(encoding="utf-8")
        self.assertNotIn("google-genai", defaults)
        self.assertNotIn("python-dotenv", defaults)
        self.assertIn("google-genai==2.11.0", optional)
        self.assertIn("python-dotenv", optional)


if __name__ == "__main__":
    unittest.main()
