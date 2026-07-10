from types import SimpleNamespace
import sys
import types
import unittest

import torch

torch_sparse_stub = types.ModuleType("torch_sparse")
torch_sparse_stub.SparseTensor = object
sys.modules.setdefault("torch_sparse", torch_sparse_stub)

from train_retrieval_gamlp_products import (
    RetrievalEmbeddingNet,
    aggregate_retrieved_features,
    should_refresh_retrieval,
    trainable_retrieved_batch,
)


class TrainableRetrievalTest(unittest.TestCase):
    def test_retrieval_embedding_net_returns_normalized_embeddings(self):
        model = RetrievalEmbeddingNet(in_feats=6, hidden=8, out_feats=3, n_layers=2, dropout=0.0)
        x = torch.randn(5, 6)

        out = model(x)

        self.assertEqual(out.shape, (5, 3))
        self.assertTrue(torch.allclose(out.norm(p=2, dim=1), torch.ones(5), atol=1e-5))

    def test_aggregate_retrieved_features_uses_softmax_weighted_neighbors(self):
        feats = [
            torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 2.0],
                    [3.0, 0.0],
                ]
            )
        ]
        neighbors = torch.tensor([[1, 2], [0, 2], [0, 1]])
        scores = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
        args = SimpleNamespace(retrieval_temp=1.0, cache_dtype="float32", aggregation_chunk_size=2)

        out = aggregate_retrieved_features(feats, neighbors, scores, args)[0]

        expected_first = torch.tensor([1.5, 1.0])
        expected_second = torch.softmax(torch.tensor([2.0, 0.0]), dim=0)[0] * feats[0][0]
        expected_second = expected_second + torch.softmax(torch.tensor([2.0, 0.0]), dim=0)[1] * feats[0][2]
        expected_third = torch.softmax(torch.tensor([0.0, 2.0]), dim=0)[0] * feats[0][0]
        expected_third = expected_third + torch.softmax(torch.tensor([0.0, 2.0]), dim=0)[1] * feats[0][1]
        expected = torch.stack([expected_first, expected_second, expected_third], dim=0)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

    def test_should_refresh_retrieval_schedule(self):
        self.assertTrue(should_refresh_retrieval(epoch=0, update_every=10, warmup_epochs=0))
        self.assertFalse(should_refresh_retrieval(epoch=1, update_every=10, warmup_epochs=0))
        self.assertTrue(should_refresh_retrieval(epoch=10, update_every=10, warmup_epochs=0))
        self.assertFalse(should_refresh_retrieval(epoch=10, update_every=0, warmup_epochs=0))
        self.assertFalse(should_refresh_retrieval(epoch=5, update_every=2, warmup_epochs=6))
        self.assertTrue(should_refresh_retrieval(epoch=6, update_every=2, warmup_epochs=6))

    def test_trainable_retrieved_batch_backpropagates_to_encoder(self):
        feats = [
            torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 2.0],
                    [3.0, 0.0],
                ]
            ),
            torch.tensor(
                [
                    [0.0, 1.0],
                    [2.0, 0.0],
                    [0.0, 3.0],
                ]
            ),
        ]
        neighbors = torch.tensor([[1, 2], [0, 2], [0, 1]])
        args = SimpleNamespace(retrieval_temp=1.0)
        encoder = RetrievalEmbeddingNet(in_feats=4, hidden=5, out_feats=3, n_layers=2, dropout=0.0)

        retrieved = trainable_retrieved_batch(
            encoder,
            feats,
            batch=torch.tensor([0, 1]),
            neighbors=neighbors,
            args=args,
            device=torch.device("cpu"),
        )
        loss = sum(x.sum() for x in retrieved)
        loss.backward()

        grad_norm = sum(
            float(param.grad.abs().sum().item()) for param in encoder.parameters() if param.grad is not None
        )
        self.assertGreater(grad_norm, 0.0)


if __name__ == "__main__":
    unittest.main()
