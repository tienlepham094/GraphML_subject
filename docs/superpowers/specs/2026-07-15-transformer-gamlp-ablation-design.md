# Transformer GAMLP Ablation Study Design

## Goal

Make `kaggle-train-both-gamlp.ipynb` run a quick, reproducible ablation study
for `train_transformer_gamlp_products.py`, and visualize its core and appendix
results in the notebook.

## Scope and Protocol

- Dataset: the existing Amazon Computers dataset loaded by `load_dataset.py`.
- Training mode: `plain` only; RLU is out of scope.
- Replication: one fixed seed per configuration (`seed=0`). Results must be
  labelled exploratory because no variance estimate is available.
- Fairness controls: all ablations use the same data split, epochs, optimizer,
  learning rate, batch size, hop count, hidden size, cache directory, and
  output root. Validation accuracy selects the checkpoint whose test accuracy
  is reported.
- The full model retains the existing mean and symmetric-normalized feature
  tokens in every core ablation. Feature operators are not ablated.

## Research Questions

1. **RQ1 — Transformer encoder:** Does contextual Transformer encoding of the
   multi-hop graph tokens improve accuracy?
2. **RQ2 — Gated classifier:** Does the gated residual classifier improve
   accuracy after token fusion?
3. **RQ3 — Training sensitivity (appendix):** How sensitive is the full
   Transformer GAMLP to hop dropout, Transformer depth, and attention-head
   count?

## Main Ablation Matrix

The notebook runs these three configurations in plain mode:

| ID | `--token-layers` | `--classifier-layers` | Answers |
| --- | ---: | ---: | --- |
| `full` | 2 | 2 | Reference model |
| `no_transformer` | 0 | 2 | RQ1 |
| `no_gated_classifier` | 2 | 0 | RQ2 |

The no-Transformer configuration preserves shared projection, learned token
positions, token pooling, the raw-token residual, and the classifier. It only
replaces the Transformer encoder with an identity operation. The no-gated
configuration preserves the classifier input projection and output layer but
uses zero `GatedResidualBlock` modules.

## Appendix Sensitivity Matrix

Each appendix configuration starts from the full model and changes exactly one
parameter:

| Sweep | Values | Fixed full-model value |
| --- | --- | --- |
| Hop dropout | `0.0`, `0.1`, `0.2` | `0.1` |
| Transformer depth | `1`, `2`, `3` layers | `2` |
| Attention heads | `4`, `8` heads | `8` |

Duplicate full-model settings are executed once and reused in the appendix
plots. With the main reference included, this yields eight unique runs:
`full`, `no_transformer`, `no_gated_classifier`, hop-dropout `0.0` and `0.2`,
depth `1` and `3`, and heads `4`.

## Implementation Design

### Training runner

`train_transformer_gamlp_products.py` must accept zero Transformer layers.
When `--token-layers 0`, `TransformerGAMLP.token_encoder` is an identity
module; positive values retain the existing `nn.TransformerEncoder` behavior.
`--classifier-layers 0` must remain valid and naturally construct no gated
residual blocks. The run result must include the model hyperparameters needed
to identify an ablation after training: token layers, classifier layers, heads,
and hop dropout.

### Notebook execution

The Transformer section gains an `RUN_TRANSFORMER_ABLATIONS` switch and a
declarative configuration list. It builds one command per unique run, writes
each run to an isolated subdirectory under
`outputs/transformer_gamlp_ablation/<configuration-id>`, and keeps the
existing single full-model training cell available for a non-ablation run.
Smoke-test overrides apply to every command.

### Visualization

The notebook reads the newest `results.json` beneath each configuration
directory and displays:

- a core table with configuration ID, best validation accuracy, and test
  accuracy at the best validation checkpoint;
- a grouped core bar chart for validation and test accuracy;
- three appendix charts, one per sweep, plotting validation and test accuracy
  against the swept parameter;
- a clear note that values use a single seed and are exploratory.

Missing runs must be skipped with a readable message so a user can execute a
subset without breaking the dashboard.

## Validation

1. Add focused Python tests that construct the model with zero token layers
   and zero classifier layers, run a small CPU forward pass, and verify output
   shape and finite logits.
2. Run the new tests and the repository syntax check:
   `python3 -m py_compile GAMLP_original/train_gamlp_products.py train_transformer_gamlp_products.py load_dataset.py`.
3. Inspect the notebook as JSON and compile its code cells to catch malformed
   source during the local check.
4. On Kaggle, run `SMOKE_TEST=True` with the ablation switch enabled and
   confirm each configuration writes `results.json` and the dashboard renders.
