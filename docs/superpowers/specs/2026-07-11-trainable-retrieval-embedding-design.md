# Trainable Retrieval Embedding Design

## Goal

Update `train_retrieval_gamlp_products.py` so retrieval neighbors are produced from a trainable embedding encoder and refreshed periodically during GAMLP training.

## Scope

This change modifies the existing retrieval-guided GAMLP runner only. It keeps the original static hop feature precomputation, output directory structure, metrics files, checkpoint behavior, and saved final artifacts.

## Architecture

The script will add a `RetrievalEmbeddingNet` that consumes the concatenated precomputed hop features `[X0, X1, ..., XK]` and emits L2-normalized retrieval vectors. The encoder is trained together with the classifier through the supervised cross-entropy loss. Neighbor search remains non-differentiable: the current encoder state is used to periodically rebuild top-k neighbor ids and scores, and batches use those ids to aggregate retrieved hop features.

Retrieval refresh happens at epoch 0 and every `--retrieval-update-every` epochs after `--retrieval-warmup-epochs`. A value of `0` disables periodic refresh after the initial build. The encoder can optionally stop training after `--freeze-retrieval-encoder-after` epochs.

## Components

- `RetrievalEmbeddingNet`: small MLP projection from concatenated hop features to retrieval embeddings.
- `encode_retrieval_embeddings`: full-graph batched encoder inference for retrieval rebuilds.
- `compute_retrieval_from_embeddings`: existing FAISS or torch search and score handling, adapted to accept embeddings directly.
- `aggregate_retrieved_features`: shared helper that aggregates static hop features from neighbor ids and score weights.
- Training loop updates: rebuild retrieval tensors at configured epochs, include encoder parameters in the optimizer while unfrozen, and save encoder state in checkpoints.

## CLI

Add these arguments:

- `--trainable-retrieval`: enable trainable retrieval embeddings.
- `--retrieval-embed-dim`: output dimension for retrieval embeddings, default `128`.
- `--retrieval-encoder-hidden`: hidden dimension for the retrieval encoder, default `256`.
- `--retrieval-encoder-layers`: number of MLP layers, default `2`.
- `--retrieval-update-every`: epoch interval for retrieval rebuilds, default `10`; `0` means build once.
- `--retrieval-warmup-epochs`: first epoch where periodic updates are allowed, default `0`.
- `--freeze-retrieval-encoder-after`: epoch at which to freeze the encoder, default `-1` for never.

Existing static retrieval modes remain available when `--trainable-retrieval` is not set.

## Data Flow

1. Load dataset and precompute hop features on CPU.
2. Build the model and, if enabled, the retrieval encoder.
3. Build initial retrieval neighbors and aggregated retrieved hop features.
4. Train mini-batches using graph hop features and the most recently aggregated retrieval hop features.
5. At configured epochs, run the encoder over all nodes, rebuild top-k neighbors and scores, and re-aggregate retrieved hop features.
6. Save final logits, attention, gates, neighbors, scores, model checkpoint, and retrieval encoder checkpoint state.

## Error Handling

If `--eval-only` is used with `--trainable-retrieval`, the checkpoint must contain a `retrieval_encoder_state`. If not, the script raises a clear `ValueError`. Retrieval cache files are ignored for trainable retrieval during training because cached neighbors become stale as the encoder changes.

## Testing

Add focused unit tests that import the training script without loading data and verify:

- `RetrievalEmbeddingNet` returns normalized embeddings with the requested shape.
- aggregation from known neighbors and scores produces expected weighted hop features.
- the retrieval refresh schedule updates at epoch 0 and configured intervals.

Run `python -m py_compile` on the training scripts and run the new tests.
