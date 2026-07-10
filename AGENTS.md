# Repository Guidelines

## Project Structure & Module Organization

This repository contains Kaggle-ready experiments for GAMLP on `ogbn-products`.

- `train_retrieval_gamlp_products.py` implements the retrieval-guided adaptive multi-hop GAMLP model.
- `GAMLP_original/train_gamlp_products.py` contains a simplified reproduction runner for original GAMLP, including plain and RLU modes.
- `load_dataset.py` provides dataset loading helpers used by notebooks and training scripts.
- `requirements.txt` lists Python dependencies for local or Kaggle setup.
- `plans/` stores design notes, while notebooks such as `EDA.ipynb` are exploratory.
- Runtime outputs are written under `outputs/`, including logs, checkpoints, logits, metrics, and cached features when enabled.

Avoid committing generated artifacts such as `outputs/`, `__pycache__/`, downloaded OGB data, or Kaggle notebook exports unless explicitly needed.

## Build, Test, and Development Commands

Activate the local environment before running commands:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the original baseline:

```bash
python GAMLP_original/train_gamlp_products.py --mode plain --cache-features
```

Run the retrieval-guided model:

```bash
python train_retrieval_gamlp_products.py --cache-features --cache-retrieval
```

Check Python syntax:

```bash
python -m py_compile GAMLP_original/train_gamlp_products.py train_retrieval_gamlp_products.py load_dataset.py
```

## Coding Style & Naming Conventions

Use Python 3 with 4-space indentation. Prefer clear function names such as `precompute_features`, `train_epoch`, and `evaluate`. Keep CLI arguments lowercase with hyphenated names, for example `--batch-size` and `--cache-features`. Use `Path` for filesystem paths and structured JSON or JSONL for saved results.

## Testing Guidelines

There is no dedicated test suite yet. At minimum, run `py_compile` before committing. For functional checks, run one short smoke test with `--epochs 1`, a small retrieval setting such as `--retrieval-topk 8`, and caching enabled. Verify that expected artifacts such as `train.log`, `metrics.jsonl`, checkpoint files, logits, and `results.json` are created under `outputs/`.

## Commit & Pull Request Guidelines

The current Git history uses short, imperative messages such as `add read dataset`. Continue using concise commit messages that describe the change, for example `add retrieval training metrics` or `fix dataset loading path`.

Pull requests should include the command run, dataset/runtime environment, key validation metrics, and any changes to default hyperparameters or output formats. Mention whether generated artifacts were intentionally included.

## Configuration Tips

The default dataset path is `/kaggle/working/data`. FAISS is optional; the retrieval script falls back to torch search, but FAISS HNSW is recommended for full `ogbn-products` runs.
