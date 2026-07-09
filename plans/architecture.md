# GAMLP Architecture and Retrieval-Guided Improvement

## Purpose

This project targets node classification on `ogbn-products`. It contains two main training paths:

- `GAMLP_original/train_gamlp_products.py`: a simplified PyG reproduction of original GAMLP ideas.
- `train_retrieval_gamlp_products.py`: an improved Retrieval-Guided Adaptive Multi-Hop GAMLP model.

Both scripts are designed for Kaggle, use `PygNodePropPredDataset`, and precompute multi-hop features with `torch_sparse.SparseTensor`.

## Original GAMLP Architecture

GAMLP stands for Graph Attention Multi-Layer Perceptron. It follows a decoupled GNN design:

1. Precompute graph-smoothed node features for multiple hops.
2. Feed the hop features into an MLP-based model.
3. Learn attention weights over hops.
4. Combine hop representations.
5. Classify nodes with an MLP head.

For `ogbn-products`, the input is a list of features:

```text
X_0, X_1, X_2, ..., X_K
```

where `X_0` is the original node feature and `X_i` is the mean-aggregated feature after `i` graph propagation steps.

### R-GAMLP

Recursive GAMLP computes hop attention sequentially. The attention for a later hop depends on a weighted history of previous hops. This lets the model adaptively decide whether local, medium-range, or long-range graph information is useful for each node.

### JK-GAMLP

Jumping-Knowledge GAMLP first concatenates all hop features to build a reference representation. Each hop is then scored against this reference, producing adaptive hop weights.

### RLU Extension

Reliable Label Utilization, or RLU, is a multi-stage training strategy:

1. Train a first-stage GAMLP model.
2. Use confident predictions as pseudo labels.
3. Propagate label embeddings through the graph.
4. Train later stages with both supervised labels and reliable pseudo-label distillation.

RLU can improve benchmark performance, but it increases training complexity and runtime.

## Current Retrieval-Guided Improvement

The improved model adds semantic retrieval to the multi-hop GAMLP pipeline:

```text
OGBN-Products
-> precompute K-hop graph features
-> build retrieval index from node embeddings
-> retrieve top-k semantic neighbors
-> aggregate retrieved features
-> adaptive hop attention + retrieval gate
-> classifier
```

### Retrieval Index

The script builds a retrieval embedding from either:

- `hop0`: original node features only.
- `mean_hops`: the mean of all precomputed hop features.

The default backend is `auto`: use FAISS HNSW when available, otherwise fall back to exact chunked torch cosine search.

### Retrieved Feature Aggregation

For each node, the model retrieves top-k semantically similar nodes. Their hop features are aggregated with softmax-normalized cosine scores:

```text
R_i^h = weighted_sum(X_j^h for j in top-k retrieved neighbors of node i)
```

This creates retrieved hop features:

```text
R_0, R_1, R_2, ..., R_K
```

### Retrieval Gate

For each hop, the model learns a gate:

```text
gate_h = sigmoid(Linear([graph_h, retrieval_h]))
fused_h = graph_h + gate_h * retrieval_h
```

The gate controls how much semantic retrieval should influence each node and hop. This is useful because retrieval can help isolated or weakly connected nodes, but can also introduce noise.

### Adaptive Hop Attention

After graph and retrieval features are fused per hop, the model applies GAMLP-style hop attention. The classifier receives the weighted sum of fused hop representations.

## Expected Benefits

- Adds semantic neighbors that are not directly connected in the graph.
- Helps nodes with sparse or noisy graph neighborhoods.
- Allows the model to combine structural smoothing and feature-space similarity.
- Keeps the GAMLP advantage of precomputed propagation and mini-batch MLP training.

## Main Risks

- Retrieval can reinforce feature bias if semantically similar nodes have different labels.
- Exact torch retrieval is expensive on full `ogbn-products`; FAISS is recommended.
- Top-k retrieved tensors and cached hop features require significant disk and memory.
- Retrieval from raw features may be weaker than retrieval from trained embeddings.

## Recommended Improvement Ideas

### 1. Trainable Retrieval Embeddings

Instead of retrieving from raw or averaged hop features, train a small projection model first:

```text
z_i = normalize(MLP([X_0, X_1, ..., X_K]))
```

Then build the retrieval index from `z_i`. This may improve semantic neighbor quality.

### 2. Class-Aware Retrieval Filtering

During later training stages, use confident predictions to reduce noisy retrieval:

- keep retrieved neighbors with compatible pseudo labels;
- downweight neighbors with low prediction confidence;
- exclude neighbors predicted as very different classes.

### 3. Retrieval Dropout

Randomly drop a fraction of retrieved neighbors during training. This can prevent the model from overfitting to fixed top-k neighbors.

### 4. Per-Class or Per-Degree Analysis

Evaluate where retrieval helps:

- low-degree nodes vs high-degree nodes;
- minority classes vs majority classes;
- nodes with low graph homophily.

Use this analysis to tune `--retrieval-topk`, retrieval temperature, and gate regularization.

### 5. Hybrid Structural + Semantic Retrieval

Combine retrieved semantic neighbors with graph neighbors:

```text
retrieval_score = cosine_score + beta * graph_proximity_score
```

This can reduce bad semantic matches while preserving useful non-local retrieval.

### 6. Gate Regularization

Add a regularization term to encourage stable retrieval use:

- small L1 penalty on retrieval gates;
- entropy regularization on hop attention;
- warm up retrieval gates from low values in early epochs.

### 7. Compare Against Strong Baselines

Run controlled comparisons:

- original GAMLP plain;
- GAMLP + RLU;
- retrieval-GAMLP without gate;
- retrieval-GAMLP with gate;
- retrieval-GAMLP with different top-k values.

Keep seeds, splits, feature cache, and training budget fixed.

## Suggested Experiment Order

1. Run original plain GAMLP for a baseline.
2. Run retrieval-GAMLP with `--retrieval-topk 4 --epochs 1` as a smoke test.
3. Run retrieval-GAMLP with FAISS HNSW and `--retrieval-topk 16`.
4. Compare validation accuracy, test accuracy, training time, and memory use.
5. Inspect saved `hop_attention.pt` and `retrieval_gates.pt` to understand model behavior.

## Useful Outputs

Training scripts save:

- `train.log`: full training log.
- `metrics.jsonl`: per-epoch metrics.
- `best_model.pt` or `best_stage_*.pt`: checkpoint.
- `logits.pt` and `logits.npy`: final logits.
- `results.json`: final summary.
- retrieval model only: `hop_attention.pt`, `retrieval_gates.pt`, `retrieval_neighbors.pt`, and `retrieval_scores.pt`.
