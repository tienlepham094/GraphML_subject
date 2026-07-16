# Transformer GAMLP Ablation Study

## Objective

This study evaluates which architectural components of the enhanced
Transformer GAMLP contribute to node-classification performance on the Amazon
Computers dataset. All experiments use the `plain` training mode and one fixed
seed, so they are exploratory comparisons rather than estimates of
run-to-run variability.

## Architecture

The model keeps GAMLP's scalable preprocessing strategy: graph propagation is
performed once before training, and the resulting node representations are
cached as CPU-resident feature matrices. For a node feature matrix `X` and
`K = 5` graph hops, preprocessing creates `2K + 1 = 11` tokens:

| Token group | Tokens for `K` hops | Operator and role |
| --- | --- | --- |
| Raw/mean branch | `X`, `mean_1(X)`, ..., `mean_K(X)` | Row-normalized neighbor averaging; preserves the original GAMLP path. |
| Symmetric branch | `sym_1(X)`, ..., `sym_K(X)` | Degree-aware propagation using `D^-1/2 A D^-1/2`; supplies an alternative smoothing operator. |


  token 0: original features of v
  token 1: average features from 1-hop neighbors
  token 2: average features from 2-hop neighbors
  ...
  token 6: symmetrically normalized 1-hop features
  ...
  token 10: symmetrically normalized 5-hop features

  So the Transformer receives multiple “views” of the same node and uses attention to combine them.

The raw feature is included once and is not duplicated in the symmetric
branch. The feature operators are deliberately fixed in this study: every
core configuration receives the same 11 tokens, so the ablations isolate the
neural architecture after propagation rather than changing the graph input.

### Per-node forward pass

For a mini-batch of `B` nodes, each token has input width `F` and the model
hidden width is `H = 256`. The forward pass is:

```text
11 feature tokens, each [B, F]
        │
        ├─ input dropout
        ▼
stack into [B, 11, F]
        │
        ├─ shared Linear(F → H) → GELU → LayerNorm
        ├─ add learned position embedding [1, 11, H]
        └─ training-only hop dropout (raw token is always kept)
        ▼
contextual token encoder: TransformerEncoder [B, 11, H]
        │
        ├─ scalar pooling score for every token
        ├─ softmax across the 11 tokens
        └─ weighted sum
        ▼
fused representation [B, H] + encoded raw-token residual [B, H]
        │
        ├─ LayerNorm → Linear(H → H) → GELU
        ├─ two gated residual blocks
        ├─ final LayerNorm
        └─ Linear(H → number of classes)
        ▼
class logits [B, number of classes]
```

The projection is shared across all tokens, while the learned position
embedding identifies both propagation depth and operator. Consequently, the
Transformer can distinguish, for example, `mean_hop_2` from `sym_hop_2` even
though both use the same projection weights. The token sequence uses
`batch_first=True`; each encoder layer is pre-normalized, uses multi-head
self-attention, a GELU feed-forward sublayer of width `H × 2`, and residual
connections. The default encoder has two layers and eight heads, so `H` must be
divisible by the head count.

The pooling head is a learned scorer, not a fixed average. For encoded token
`t_i`, it computes a scalar `s_i` and normalized weight `a_i = softmax(s)_i`;
the fused vector is `z = Σ_i a_i t_i`. The encoded raw token `t_0` is then
added to `z` before the classifier input projection. This residual preserves
the original node features when the learned pooling head places most of its
mass on propagated tokens.

Each gated residual classifier block uses a pre-normalized input and expands
it into a gate and value:

```text
(g, v) = split(Linear(LayerNorm(x)))
u = Linear(GELU(g) ⊙ v)
x_next = x + Dropout(u)
```

The default has two such blocks with hidden width `H`. The gate controls how
much of the value pathway is written into the residual stream, while the
residual connection keeps the fused representation available to later
layers. The output LayerNorm and classifier projection produce the final
class logits.

### Component boundaries used by the ablations

The ablations remove modules without changing token construction, hidden
width, pooling, or the output interface:

- **Full:** Transformer encoder with two layers followed by two gated residual
  classifier blocks.
- **No Transformer:** the token encoder is replaced with `Identity`. Shared
  projection, positional embeddings, hop dropout, learned pooling, the
  encoded-raw-token residual, and both classifier blocks remain active. This
  measures the value of contextual token interaction.
- **No gated classifier:** the Transformer and pooling remain active, but the
  classifier `ModuleList` contains zero gated residual blocks. The classifier
  input projection, output LayerNorm, and final linear classifier remain. This
  measures the value of gated depth after token fusion rather than removing
  classification capacity entirely.

The RLU label branch exists in the training runner but is disabled here by
`--mode plain`; therefore, all reported differences come from the feature
token encoder, token pooling path, or gated classifier under comparison.

## Comparison with Original GAMLP

The reference baseline is the repository's `R_GAMLP` implementation in
`GAMLP_original/train_gamlp_products.py`. Both models use offline graph
propagation, mini-batch supervised training, the same dataset loader and
validation-selected checkpoint rule. Their learned architectures differ in
how they encode and combine propagated representations:

| Component | Original `R_GAMLP` | Transformer GAMLP |
| --- | --- | --- |
| Graph operators | Mean aggregation only: `X`, `mean_1(X)`, ..., `mean_K(X)` | Mean aggregation plus symmetric normalization: `X`, `mean_1..K(X)`, `sym_1..K(X)` |
| Number of representations at `K=5` | `K+1 = 6` | `2K+1 = 11` |
| Per-hop encoding | One independent two-layer `FeedForwardNet` per hop, optionally with BatchNorm and PReLU | One shared `Linear(F→H) → GELU → LayerNorm` applied to every token |
| Cross-hop interaction before fusion | Recursive attention: each later score sees a weighted history of earlier hops and the current hop | Multi-head self-attention: every token can interact with every hop/operator token in each encoder layer |
| Fusion | Node-wise softmax weights over the recursive attention scores | Learned scalar score per contextualized token followed by softmax-weighted pooling |
| Raw-feature residual | Project the original raw feature with `res_fc`, add it to the fused hidden state, then apply PReLU and dropout | Add the encoded raw token `t_0` to the pooled representation before the classifier input projection |
| Classifier | `FeedForwardNetII` with dense/graph-convolution-style residual layers | Two LayerNorm-gated residual blocks, output LayerNorm, and a linear class head |
| Label branch | Optional RLU branch adds propagated label embeddings through `label_fc` | Optional RLU branch is structurally available, but disabled in this plain-mode study |

### What the comparison tests

Original `R_GAMLP` is a strong test of the standard GAMLP hypothesis: fixed
multi-hop propagation followed by node-wise recursive selection of the useful
hop. Transformer GAMLP tests three extensions to that baseline:

1. **More graph views:** symmetric normalization adds degree-aware features,
   so an improvement cannot be attributed to Transformer layers alone unless
   the feature-token input is also controlled.
2. **Contextual token encoding:** self-attention can model relationships among
   all hops and operators before pooling, whereas original `R_GAMLP` encodes
   hops independently and exposes only a recursive attention history.
3. **Different output stage:** gated residual blocks replace the original
   `FeedForwardNetII` classifier, providing a second architectural change after
   fusion.

The core ablation isolates the second and third extensions inside Transformer
GAMLP. It does not isolate the extra symmetric operator from the Transformer.
Therefore, the strongest claim supported by the full-versus-original result
is that the complete multi-operator Transformer architecture improves over
original GAMLP; the full-versus-no-Transformer result measures the incremental
value of contextual encoding while holding the multi-operator input fixed.

### Fair baseline requirements

For a direct comparison, run original `R_GAMLP` with the same seed, dataset
split, number of hops, hidden width, optimizer, learning rate, batch size,
epochs, evaluation frequency, and checkpoint patience as the Transformer
model. In particular, override original GAMLP's larger default hidden width
(`512`) with the study width (`256`) and use `--method R_GAMLP`; otherwise a
parameter-count difference is confounded with the architecture comparison.
The original baseline should use its normal mean-hop inputs, while the
Transformer model uses the fixed 11-token multi-operator input described
above. Record parameter count, preprocessing time, training time, peak GPU
memory, validation accuracy, and test accuracy at the selected checkpoint.

Recommended baseline command:

```bash
python GAMLP_original/train_gamlp_products.py \
  --dataset-root data \
  --output-dir outputs/gamlp_original_comparison \
  --mode plain \
  --method R_GAMLP \
  --seed 0 \
  --num-hops 5 \
  --hidden 256 \
  --epochs 300 \
  --batch-size 50000 \
  --lr 0.001 \
  --weight-decay 1e-4 \
  --cache-features
```

## Research Questions

1. **RQ1 — Transformer encoder.** Does contextual Transformer encoding of
   multi-hop graph tokens improve accuracy?
2. **RQ2 — Gated classifier.** Does the gated residual classifier improve
   accuracy after token fusion?
3. **RQ3 — Training sensitivity.** How sensitive is the full Transformer
   GAMLP to hop dropout, Transformer depth, and attention-head count?

## Experimental Protocol

- **Dataset:** Amazon Computers, loaded through `load_dataset.py`.
- **Mode:** `plain`; RLU is not included.
- **Seed:** `0` for every configuration.
- **Shared feature inputs:** raw, mean-propagated, and symmetric-normalized
  graph tokens are retained for every run.
- **Shared settings:** dataset split, epochs, optimizer, learning rate, batch
  size, hidden size (`256`), number of graph hops (`5`), feature cache, and
  output root are fixed across configurations.
- **Selection rule:** report test accuracy at the checkpoint with the best
  validation accuracy.

## Main Architectural Ablation

| Configuration | Token layers | Gated classifier blocks | Research question |
| --- | ---: | ---: | --- |
| Full | 2 | 2 | Reference model |
| No Transformer | 0 | 2 | RQ1 |
| No gated classifier | 2 | 0 | RQ2 |

The **No Transformer** variant uses an identity token encoder. It keeps token
projection, learned token positions, attention pooling, the raw-token
residual, and the classifier unchanged. The **No gated classifier** variant
uses the existing classifier input projection and output layer with zero gated
residual blocks.

## Appendix: Training-Choice Sensitivity

Each appendix run changes one setting from the full-model defaults.

| Sweep | Values | Full-model default |
| --- | --- | --- |
| Hop dropout | `0.0`, `0.1`, `0.2` | `0.1` |
| Transformer depth | `1`, `2`, `3` | `2` |
| Attention heads | `4`, `8` | `8` |

The full configuration is shared across all appendix plots. Consequently, the
notebook executes eight unique configurations rather than re-running duplicate
default settings.

## Running the Study on Kaggle

In `kaggle-train-both-gamlp.ipynb`, begin with:

```python
SMOKE_TEST = True
RUN_TRANSFORMER = False
RUN_TRANSFORMER_ABLATIONS = True
```

The ablation cell writes each configuration under:

```text
outputs/transformer_gamlp_ablation/<configuration-id>/<timestamped-run>/
```

Each completed run contains `results.json`, `metrics.jsonl`, a checkpoint, and
logits. After smoke testing, set `SMOKE_TEST = False` for the full experiment.

## Results Template

Fill this table using the notebook's core ablation dashboard.

| Configuration | Best validation accuracy (%) | Test accuracy at best validation (%) |
| --- | ---: | ---: |
| Full | — | — |
| No Transformer | — | — |
| No gated classifier | — | — |

### Interpretation Guide

- A Full-versus-No-Transformer difference addresses RQ1.
- A Full-versus-No-gated-classifier difference addresses RQ2.
- The three appendix plots address RQ3 by showing accuracy as each training
  setting changes around the full-model default.
- Do not claim statistical significance from this study: each configuration
  uses only one seed. Follow up promising findings with at least three seeds.

## Expected Visual Outputs

The notebook dashboard produces:

1. A grouped bar chart for the three core configurations, showing best
   validation accuracy and test accuracy at the validation-selected checkpoint.
2. Three appendix plots for hop dropout, Transformer depth, and attention
   heads, each showing validation and test accuracy.

All visualizations state that they are single-seed exploratory results.
