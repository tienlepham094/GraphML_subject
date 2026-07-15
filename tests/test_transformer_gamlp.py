from types import SimpleNamespace
import sys
import types
import unittest

import torch

torch_sparse_stub = types.ModuleType("torch_sparse")
torch_sparse_stub.SparseTensor = object
sys.modules.setdefault("torch_sparse", torch_sparse_stub)

from train_transformer_gamlp_products import TransformerGAMLP


def model_args(token_layers, classifier_layers):
    return SimpleNamespace(
        num_heads=2,
        input_drop=0.0,
        hop_dropout=0.0,
        ffn_multiplier=2,
        attention_dropout=0.0,
        dropout=0.0,
        classifier_layers=classifier_layers,
        label_drop=0.0,
        label_hidden=8,
        token_layers=token_layers,
    )


class TransformerGAMLPTest(unittest.TestCase):
    def test_zero_token_layers_uses_identity_encoder_and_produces_logits(self):
        model = TransformerGAMLP(4, 8, 3, 3, model_args(0, 2))

        logits = model([torch.randn(5, 4) for _ in range(3)])

        self.assertIsInstance(model.token_encoder, torch.nn.Identity)
        self.assertEqual(logits.shape, (5, 3))
        self.assertTrue(torch.isfinite(logits).all())

    def test_zero_classifier_blocks_produce_logits(self):
        model = TransformerGAMLP(4, 8, 3, 3, model_args(2, 0))

        logits = model([torch.randn(5, 4) for _ in range(3)])

        self.assertEqual(len(model.classifier), 0)
        self.assertEqual(logits.shape, (5, 3))
        self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
