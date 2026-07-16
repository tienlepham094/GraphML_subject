import json
from pathlib import Path
import unittest


NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "kaggle-train-both-gamlp.ipynb"


class KaggleNotebookKHopSweepTest(unittest.TestCase):
    def test_notebook_defines_and_visualizes_transformer_khop_sweep(self):
        notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])

        self.assertIn("RUN_TRANSFORMER_KHOP_SWEEP", source)
        self.assertIn("TRANSFORMER_KHOP_VALUES = [2, 3, 4, 5, 6]", source)
        self.assertIn('"--num-hops", str(num_hops)', source)
        self.assertIn('"transformer_gamlp_khop"', source)
        self.assertIn('result["best_test"]', source)
        self.assertIn('title="Transformer GAMLP k-hop sensitivity (single seed)"', source)
        self.assertNotIn('result["best_val"]', source[source.index("# Transformer GAMLP k-hop sensitivity"):])


if __name__ == "__main__":
    unittest.main()
