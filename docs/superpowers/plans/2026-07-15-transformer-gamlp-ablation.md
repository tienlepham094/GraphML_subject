# Transformer GAMLP Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a runnable, single-seed plain-mode Transformer GAMLP ablation study to the Kaggle notebook, including core and appendix visualizations.

**Architecture:** The model accepts a zero-depth Transformer by using `nn.Identity`, making the encoder-removal ablation explicit without changing token preparation or pooling. The notebook holds a declarative set of unique experiments, invokes the existing runner once per configuration, and reads result files into core and appendix charts.

**Tech Stack:** Python 3, PyTorch, unittest, Jupyter Notebook JSON, pandas, matplotlib.

## Global Constraints

- Use Amazon Computers through the existing `load_dataset.py` path.
- Run only `--mode plain`, with one fixed seed (`0`) per configuration.
- Keep mean plus symmetric-normalized feature tokens in every configuration.
- Preserve pre-existing user edits in `kaggle-train-both-gamlp.ipynb`.
- Keep data split, optimizer, epochs, batch size, hidden size, hop count, cache directory, and output root identical except for the declared sweep parameter.
- Label all results as single-seed exploratory values.

---

### Task 1: Support a no-Transformer model

**Files:**
- Create: `tests/test_transformer_gamlp.py`
- Modify: `train_transformer_gamlp_products.py:155-230`

**Interfaces:**
- Consumes: `TransformerGAMLP(in_feats, hidden, nclass, num_tokens, args, use_label=False)`.
- Produces: a model that accepts `args.token_layers == 0` and returns finite `(batch_size, nclass)` logits.

- [ ] **Step 1: Write the failing test**

```python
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
        num_heads=2, input_drop=0.0, hop_dropout=0.0, ffn_multiplier=2,
        attention_dropout=0.0, dropout=0.0, classifier_layers=classifier_layers,
        label_drop=0.0, label_hidden=8, token_layers=token_layers,
    )

class TransformerGAMLPTest(unittest.TestCase):
    def test_zero_token_layers_uses_identity_encoder_and_produces_logits(self):
        model = TransformerGAMLP(4, 8, 3, 3, model_args(0, 2))
        logits = model([torch.randn(5, 4) for _ in range(3)])
        self.assertIsInstance(model.token_encoder, torch.nn.Identity)
        self.assertEqual(logits.shape, (5, 3))
        self.assertTrue(torch.isfinite(logits).all())
```

- [ ] **Step 2: Verify RED**

Run: `python3 -m unittest tests.test_transformer_gamlp.TransformerGAMLPTest.test_zero_token_layers_uses_identity_encoder_and_produces_logits -v`

Expected: FAIL because the existing zero-layer encoder is not an identity module.

- [ ] **Step 3: Implement the minimum branch**

Before constructing `nn.TransformerEncoderLayer`, reject negative depth with `ValueError("--token-layers must be non-negative")`. Replace unconditional encoder creation with:

```python
if args.token_layers == 0:
    self.token_encoder = nn.Identity()
else:
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=hidden, nhead=args.num_heads,
        dim_feedforward=hidden * args.ffn_multiplier,
        dropout=args.attention_dropout, activation="gelu",
        batch_first=True, norm_first=True,
    )
    self.token_encoder = nn.TransformerEncoder(
        encoder_layer, num_layers=args.token_layers, norm=nn.LayerNorm(hidden)
    )
```

- [ ] **Step 4: Verify GREEN**

Run the Step 2 command. Expected: PASS.

- [ ] **Step 5: Commit**

`git add tests/test_transformer_gamlp.py train_transformer_gamlp_products.py && git commit -m "add transformer ablation variants"`

### Task 2: Document the no-gated-classifier variant and result metadata

**Files:**
- Modify: `tests/test_transformer_gamlp.py`
- Modify: `train_transformer_gamlp_products.py:303-320`

**Interfaces:**
- Consumes: parsed run arguments.
- Produces: `results.json["model_config"]` with `token_layers`, `classifier_layers`, `num_heads`, and `hop_dropout`.

- [ ] **Step 1: Write the model test**

Add:

```python
def test_zero_classifier_blocks_produce_logits(self):
    model = TransformerGAMLP(4, 8, 3, 3, model_args(2, 0))
    logits = model([torch.randn(5, 4) for _ in range(3)])
    self.assertEqual(len(model.classifier), 0)
    self.assertEqual(logits.shape, (5, 3))
    self.assertTrue(torch.isfinite(logits).all())
```

- [ ] **Step 2: Verify the documented current behavior**

Run: `python3 -m unittest tests.test_transformer_gamlp.TransformerGAMLPTest.test_zero_classifier_blocks_produce_logits -v`

Expected: PASS; zero blocks already produces the no-gated variant.

- [ ] **Step 3: Add result metadata**

In `run_once`, add before `write_json`:

```python
"model_config": {
    "token_layers": args.token_layers,
    "classifier_layers": args.classifier_layers,
    "num_heads": args.num_heads,
    "hop_dropout": args.hop_dropout,
},
```

- [ ] **Step 4: Verify**

Run: `python3 -m unittest tests.test_transformer_gamlp -v && python3 -m py_compile GAMLP_original/train_gamlp_products.py train_transformer_gamlp_products.py load_dataset.py`

Expected: all tests PASS; compilation exits `0`.

- [ ] **Step 5: Commit**

`git add tests/test_transformer_gamlp.py train_transformer_gamlp_products.py && git commit -m "record transformer ablation settings"`

### Task 3: Add declarative notebook ablation runs

**Files:**
- Modify: `kaggle-train-both-gamlp.ipynb` setup and Transformer training cells.

**Interfaces:**
- Consumes: `SMOKE_TEST`, `EPOCH`, `DATA_ROOT`, `OUTPUT_ROOT`, `CACHE_DIR`, `device_gpu_arg`, and `run(command, cwd)`.
- Produces: plain-mode output directories beneath `outputs/transformer_gamlp_ablation/<configuration-id>`.

- [ ] **Step 1: Add run control**

Add `RUN_TRANSFORMER_ABLATIONS = True` directly below `RUN_TRANSFORMER`.

- [ ] **Step 2: Add the exact unique configuration list**

Keep existing standalone full training behavior. In the Transformer section add:

```python
ABLATION_CONFIGS = [
    {"id": "full", "label": "Full", "sweep": None, "value": None, "args": []},
    {"id": "no_transformer", "label": "No Transformer", "sweep": None, "value": None,
     "args": ["--token-layers", "0"]},
    {"id": "no_gated_classifier", "label": "No gated classifier", "sweep": None, "value": None,
     "args": ["--classifier-layers", "0"]},
    {"id": "hop_dropout_0_0", "label": "Hop dropout = 0.0", "sweep": "Hop dropout", "value": 0.0,
     "args": ["--hop-dropout", "0.0"]},
    {"id": "hop_dropout_0_2", "label": "Hop dropout = 0.2", "sweep": "Hop dropout", "value": 0.2,
     "args": ["--hop-dropout", "0.2"]},
    {"id": "token_layers_1", "label": "Transformer depth = 1", "sweep": "Transformer depth", "value": 1,
     "args": ["--token-layers", "1"]},
    {"id": "token_layers_3", "label": "Transformer depth = 3", "sweep": "Transformer depth", "value": 3,
     "args": ["--token-layers", "3"]},
    {"id": "num_heads_4", "label": "Attention heads = 4", "sweep": "Attention heads", "value": 4,
     "args": ["--num-heads", "4"]},
]
```

Construct each command from the full-model defaults: `--mode plain --seed 0 --hidden 256 --token-layers 2 --classifier-layers 2 --num-heads 8 --hop-dropout 0.1`. Append a configuration's `args`, set `--output-dir` to `OUTPUT_ROOT / "transformer_gamlp_ablation" / config["id"]`, and append the existing smoke-test overrides. Execute only when `RUN_TRANSFORMER_ABLATIONS` is true.

- [ ] **Step 3: Add study markdown**

State RQ1, RQ2, RQ3, the three core rows, appendix sweeps, and the single-seed exploratory limitation.

- [ ] **Step 4: Validate notebook structure**

Run:

```bash
python3 - <<'PY'
import json
from pathlib import Path
nb = json.loads(Path("kaggle-train-both-gamlp.ipynb").read_text())
for index, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        compile("".join(cell["source"]), f"cell_{index}", "exec")
print("notebook JSON and code cells are valid")
PY
```

Expected: `notebook JSON and code cells are valid`.

- [ ] **Step 5: Commit**

`git add kaggle-train-both-gamlp.ipynb && git commit -m "add transformer ablation runs"`

### Task 4: Add core and appendix visualizations

**Files:**
- Modify: `kaggle-train-both-gamlp.ipynb` results dashboard section.

**Interfaces:**
- Consumes: `ABLATION_CONFIGS`, `OUTPUT_ROOT / "transformer_gamlp_ablation"`, and `results.json` metrics.
- Produces: a core table, a grouped core chart, and three sensitivity plots that tolerate missing results.

- [ ] **Step 1: Load available ablation results**

Implement `latest_ablation_result(config)`: recursively find `results.json` below the configuration directory, load the latest file, return `None` when absent. Build rows only for available results and print skipped configuration IDs.

- [ ] **Step 2: Visualize RQ1/RQ2**

Filter `full`, `no_transformer`, and `no_gated_classifier`. Display a table of labels, best validation accuracy, test accuracy at the validation-selected checkpoint, and a grouped bar chart titled `Core Transformer GAMLP ablation (single seed; exploratory)`.

- [ ] **Step 3: Visualize RQ3**

For each sweep include the `full` reference at default values `0.1`, `2`, and `8`, plus changed rows. Sort by numeric value and draw validation/test accuracy in a `1 x 3` plot titled `Appendix: training-choice sensitivity (single seed; exploratory)`. Skip a panel gracefully if it has no available rows.

- [ ] **Step 4: Re-run notebook validation**

Run the Task 3 validation script. Expected: valid JSON and code cells.

- [ ] **Step 5: Commit**

`git add kaggle-train-both-gamlp.ipynb && git commit -m "visualize transformer ablations"`

### Task 5: Final validation and Kaggle handoff

**Files:**
- Modify: none.

- [ ] **Step 1: Run all local tests**

Run: `python3 -m unittest discover -s tests -v`

Expected: all discovered tests PASS.

- [ ] **Step 2: Run static validation**

Run: `python3 -m py_compile GAMLP_original/train_gamlp_products.py train_transformer_gamlp_products.py load_dataset.py` and the Task 3 notebook validation script.

Expected: both commands exit `0`.

- [ ] **Step 3: Run the Kaggle smoke test**

Set `SMOKE_TEST = True`, `RUN_TRANSFORMER = False`, and `RUN_TRANSFORMER_ABLATIONS = True`. Execute setup, dependency, dataset, ablation, and dashboard cells. Confirm every run produces a `results.json` under its configuration directory and both core/appendix charts render.
