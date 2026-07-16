# Transformer GAMLP k-Hop Sweep Design

## Goal

Add a self-contained k-hop sensitivity experiment to
`kaggle-train-both-gamlp.ipynb` for the Transformer GAMLP runner. The
experiment measures how `--num-hops` values from 2 through 6 affect reported
test accuracy.

## Scope and Protocol

- Dataset and mode: use the existing Amazon Computers dataset in `plain` mode.
- Sweep: execute exactly five values of `--num-hops`: `2`, `3`, `4`, `5`, and
  `6`.
- Reproducibility: use the same fixed seed (`0`) for every point.
- Fairness controls: preserve the existing Transformer GAMLP hyperparameters,
  data split, epochs, optimizer, batch size, hidden size, cache directory, and
  GPU selection; only `--num-hops` changes.
- Checkpoint selection remains the runner's existing validation-selected
  checkpoint. The analysis reports only that checkpoint's `best_test` value;
  validation accuracy is intentionally not displayed.
- Results are a single-seed sensitivity study, not an estimate of variance.

## Notebook Design

The notebook will add an independent `RUN_TRANSFORMER_KHOP_SWEEP` control near
the existing Transformer settings. A declarative sequence of k-hop values will
build one command per value and write outputs to isolated directories:

`outputs/transformer_gamlp_khop/k_hop_<k>/`.

The k-hop section will be separate from the standard Transformer run and from
the existing ablation study. It will reuse the notebook's `run` helper,
`SMOKE_TEST` overrides, data root, cache directory, and device argument.

## Visualization

The notebook will add a dashboard cell that loads the newest `results.json`
for each k-hop subdirectory. It creates a compact table containing k-hop and
test accuracy, then plots one line with k-hop on the x-axis and test accuracy
(percent) on the y-axis. Missing outputs are skipped and reported so partial
Kaggle runs remain viewable.

## Validation

1. Validate notebook JSON and compile all code cells locally.
2. Run the repository's Python syntax check.
3. On Kaggle, set `SMOKE_TEST=True` and enable only the k-hop sweep; verify
   all five run directories include `results.json` and the line graph renders.
