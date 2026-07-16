# Multi-Operator Transformer GAMLP

## Goal

Provide a stronger non-retrieval GAMLP baseline than the original MLP-based
implementation while retaining GAMLP's scalable offline graph propagation.

The implementation is `train_transformer_gamlp_products.py`. It is designed
to be compared directly with `GAMLP_original/train_gamlp_products.py`: both
use the same dataset loader, splits, plain/RLU training protocol, metrics, and
checkpoint/logit artifacts.

## Motivation

Original GAMLP precomputes a list of K-hop node features and uses MLP blocks
plus node-wise hop attention. This is scalable, but it has two limitations:

1. It only receives one propagation operator: row-normalized mean aggregation.
2. Each hop is encoded largely independently before it is combined, so the
   model cannot explicitly model relationships such as “hop 3 is redundant
   with hop 2” or “a symmetric-normalized hop is more reliable for this node.”

The proposed model treats precomputed graph features as a small sequence of
tokens. A Transformer contextualizes the tokens before GAMLP-style attention
pools them for classification.

## Feature Tokens

For `--num-hops K`, preprocessing creates `2K + 1` CPU-resident tokens per
node:

| Token group | Tokens | Purpose |
| --- | --- | --- |
| Raw/mean | `X, mean(X, 1), ..., mean(X, K)` | Retains the original GAMLP mean-aggregation path. |
| Symmetric | `sym(X, 1), ..., sym(X, K)` | Adds degree-aware symmetric normalization, `D^-1/2 A D^-1/2`. |

The raw feature token is shared rather than duplicated. The generated features
are cached at `outputs/cache/<dataset>_multi_operator_hops_<K>.pt` when
`--cache-features` is enabled.

## Model Architecture

```text
cached mean/symmetric hop features
              │
              ▼
shared linear projection + learned token positions
              │
              ▼
Transformer encoder over hop/operator tokens
              │
              ├── raw-token residual ─────────────┐
              ▼                                   │
learned softmax token pooling                     │
              │                                   │
              └──────────── add ──────────────────┘
                          │
                          ▼
                  gated residual classifier
                          │
                          ▼
                        logits
```

- The Transformer has configurable depth (`--token-layers`), attention heads
  (`--num-heads`), and feed-forward width (`--ffn-multiplier`).
- Learned positions distinguish each hop/operator token even though the input
  projection is shared.
- `--hop-dropout` removes non-raw tokens during training, preventing the
  classifier from depending on one propagation scale. The raw token is always
  retained.
- The classifier uses gated residual blocks instead of a plain feed-forward
  MLP. This makes the output stage deeper without repeatedly losing the fused
  token representation.

## Training Modes

- `--mode plain` trains supervised cross-entropy on the training split.
- `--mode rlu` reuses GAMLP's multi-stage reliable label utilization: training
  labels and prior-stage teacher probabilities are propagated as label
  embeddings and added through a label branch.

The script delegates the common training/evaluation behavior to the original
GAMLP runner. It writes `train.log`, `metrics.jsonl`, stage checkpoints,
`logits_stage_*.pt`, `logits_stage_*.npy`, and `results.json` under
`outputs/transformer_gamlp` by default.

## Default Experiment

```bash
python train_transformer_gamlp_products.py \
  --dataset-root data \
  --output-dir outputs/transformer_gamlp \
  --cache-dir outputs/cache \
  --cache-features \
  --mode plain \
  --num-hops 5 \
  --hidden 256 \
  --token-layers 2 \
  --num-heads 8
```

For a quick functional check, use one epoch and a smaller batch size:

```bash
python train_transformer_gamlp_products.py \
  --cache-features --epochs 1 --batch-size 4096 --eval-every 1 --patience 1
```

The Kaggle notebook `kaggle-train-both-gamlp.ipynb` includes an equivalent
“Train Enhanced Transformer GAMLP” section and adds the resulting run to its
comparison dashboard.

## Evaluation Criteria

Compare the model to original GAMLP using the same split and seed:

1. Best validation accuracy and test accuracy at that validation checkpoint.
2. Training time and GPU memory, since token attention adds cost beyond the
   original MLP encoder.
3. Stability across seeds and sensitivity to `--hop-dropout`.
4. Plain versus RLU performance, to determine whether the stronger feature
   branch still benefits from label utilization.

The model is an architectural hypothesis, not a guaranteed improvement.
Multi-operator features and token attention increase capacity and memory use;
validation-selected experiments are required before replacing the original
baseline.
