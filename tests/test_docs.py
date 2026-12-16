"""Docs and the app must match evaluation_results.json, not the old leaked scores."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DocsMatchRunTests(unittest.TestCase):
    def test_app_and_docs_use_the_training_run(self):
        results = json.loads((ROOT / "evaluation_results.json").read_text(encoding="utf-8"))
        app = (ROOT / "app.py").read_text(encoding="utf-8")
        guide = (ROOT / "INTERVIEW_GUIDE.html").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        memory = (ROOT / "memory.md").read_text(encoding="utf-8")
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")

        self.assertIn('1 if smokes == "Yes" else 0', app)
        self.assertIn(str(results["bmi_min"]), app)
        self.assertIn(str(results["bmi_max"]), app)
        self.assertNotIn("feature-engine", requirements)
        self.assertIn("0.901", guide)
        self.assertIn("2,493", guide)
        self.assertIn("training rows only", guide.lower())
        self.assertIn("XGBoost", memory)
        self.assertIn(str(results["bmi_min"]), memory)
        self.assertIn("AdaBoost", readme)
        self.assertNotIn("0 = yes", readme)


if __name__ == "__main__":
    unittest.main()
