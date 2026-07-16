from types import SimpleNamespace
import sys
import types
import unittest

import torch

torch_sparse_stub = types.ModuleType("torch_sparse")
torch_sparse_stub.SparseTensor = object
sys.modules.setdefault("torch_sparse", torch_sparse_stub)

from train_transformer_gamlp import TransformerGAMLP


def model_args(token_layers=1, classifier_layers=1):
    return SimpleNamespace(
        num_heads=2,
        input_drop=0.0,
        hop_dropout=0.0,
        ffn_multiplier=2,
        attention_dropout=0.0,
        dropout=0.0,
        token_layers=token_layers,
        classifier_layers=classifier_layers,
    )


class LeanTransformerGAMLPTest(unittest.TestCase):
    def test_forward_returns_node_logits(self):
        model = TransformerGAMLP(4, 8, 3, 3, model_args())

        logits = model([torch.randn(5, 4) for _ in range(3)])

        self.assertEqual(logits.shape, (5, 3))
        self.assertTrue(torch.isfinite(logits).all())

    def test_forward_rejects_wrong_token_count(self):
        model = TransformerGAMLP(4, 8, 3, 3, model_args(token_layers=0, classifier_layers=0))

        with self.assertRaisesRegex(ValueError, "Expected 3 feature tokens"):
            model([torch.randn(5, 4) for _ in range(2)])


if __name__ == "__main__":
    unittest.main()
