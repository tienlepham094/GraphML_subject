# Transformer GAMLP k-Hop Sweep Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible single-seed Transformer GAMLP sweep for `--num-hops` values 2 through 6 and a test-accuracy-only line chart to the Kaggle notebook.

**Architecture:** Extend the notebook configuration with an independent k-hop sweep switch and a shared base command. Each value writes to a unique output directory while retaining the existing model settings and smoke-test behavior. A dedicated dashboard loads the newest output for each requested k and plots only `results.json["best_test"]`.

**Tech Stack:** Python 3, Jupyter Notebook JSON, pandas, matplotlib, PyTorch training runner.

## Global Constraints

- Use Amazon Computers through the notebook's existing `DATA_ROOT` and `plain` training mode.
- Execute `--num-hops` values exactly `2`, `3`, `4`, `5`, and `6`.
- Set `--seed 0` for every sweep run and change no other model or training setting.
- Save sweep runs under `outputs/transformer_gamlp_khop/k_hop_<k>`.
- Report and plot only test accuracy at the validation-selected checkpoint (`best_test`), expressed as a percentage.
- Preserve existing uncommitted notebook changes and existing baseline/ablation sections.

---

### Task 1: Add k-hop sweep execution controls

**Files:**
- Modify: `kaggle-train-both-gamlp.ipynb` configuration cell (cell 1) and Transformer GAMLP cell (cell 14).
- Test: notebook code-cell compilation check.

**Interfaces:**
- Consumes: `SMOKE_TEST`, `EPOCH`, `DATA_ROOT`, `OUTPUT_ROOT`, `CACHE_DIR`, `device_gpu_arg`, `REPO_DIR`, and `run(command, cwd)`.
- Produces: one run per `TRANSFORMER_KHOP_VALUES` value under `OUTPUT_ROOT / "transformer_gamlp_khop" / f"k_hop_{num_hops}"`.

- [ ] **Step 1: Add the configuration controls**

Add these lines below `RUN_TRANSFORMER_ABLATIONS = True` in cell 1:

```python
RUN_TRANSFORMER_KHOP_SWEEP = True
TRANSFORMER_KHOP_VALUES = [2, 3, 4, 5, 6]
```

- [ ] **Step 2: Add the k-hop sweep command loop**

Append this after the existing ablation block in cell 14:

```python
transformer_khop_base_cmd = [
    sys.executable, "train_transformer_gamlp_products.py",
    "--dataset-root", str(DATA_ROOT), "--cache-dir", str(CACHE_DIR), "--cache-features",
    "--mode", "plain", "--seed", "0", "--gpu", device_gpu_arg, "--epochs", str(EPOCH),
    "--hidden", "256", "--token-layers", "2", "--num-heads", "8",
]

if RUN_TRANSFORMER_KHOP_SWEEP:
    for num_hops in TRANSFORMER_KHOP_VALUES:
        khop_cmd = transformer_khop_base_cmd + [
            "--num-hops", str(num_hops),
            "--output-dir", str(OUTPUT_ROOT / "transformer_gamlp_khop" / f"k_hop_{num_hops}"),
        ]
        if SMOKE_TEST:
            khop_cmd += ["--epochs", "1", "--batch-size", "4096", "--eval-every", "1", "--patience", "1"]
        print("-" * 68)
        print(f"Running Transformer GAMLP k-hop sweep: k={num_hops}")
        print("-" * 68)
        run(khop_cmd, cwd=REPO_DIR)
else:
    print("RUN_TRANSFORMER_KHOP_SWEEP is False; skipped.")
```

- [ ] **Step 3: Validate notebook structure**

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

- [ ] **Step 4: Commit**

```bash
git add kaggle-train-both-gamlp.ipynb
git commit -m "add transformer k-hop sweep"
```

### Task 2: Add test-accuracy-only k-hop visualization

**Files:**
- Modify: `kaggle-train-both-gamlp.ipynb` after the existing ablation dashboard (cell 26).
- Test: notebook code-cell compilation check.

**Interfaces:**
- Consumes: `TRANSFORMER_KHOP_VALUES`, `OUTPUT_ROOT`, `json`, `pd`, and `plt`.
- Produces: a sorted two-column data frame (`k-hop`, `test accuracy`) and a single test-accuracy line chart.

- [ ] **Step 1: Add the markdown section**

Insert a markdown cell titled `## Transformer GAMLP k-Hop Sensitivity` that states the chart uses one fixed seed, changes only `--num-hops`, and reports test accuracy at the validation-selected checkpoint.

- [ ] **Step 2: Add the result loader and line chart**

Insert a code cell after the new markdown cell:

```python
# Transformer GAMLP k-hop sensitivity. One seed; test accuracy only.
def latest_khop_result(num_hops):
    run_dir = OUTPUT_ROOT / "transformer_gamlp_khop" / f"k_hop_{num_hops}"
    result_files = sorted(run_dir.glob("*/results.json"), key=lambda path: path.stat().st_mtime)
    if not result_files:
        return None
    with result_files[-1].open(encoding="utf-8") as file:
        return json.load(file)

khop_rows, missing_khops = [], []
for num_hops in TRANSFORMER_KHOP_VALUES:
    result = latest_khop_result(num_hops)
    if result is None:
        missing_khops.append(num_hops)
        continue
    khop_rows.append({"k-hop": num_hops, "test accuracy": 100 * result["best_test"]})

if missing_khops:
    print("Missing k-hop results:", ", ".join(map(str, missing_khops)))

khop_summary = pd.DataFrame(khop_rows).sort_values("k-hop") if khop_rows else pd.DataFrame()
if khop_summary.empty:
    print("No k-hop sweep results found. Run the Transformer k-hop sweep first.")
else:
    display(khop_summary.style.format({"test accuracy": "{:.2f}%"}))
    ax = khop_summary.plot(
        x="k-hop", y="test accuracy", kind="line", marker="o", legend=False,
        figsize=(8, 4), color="#4C78A8",
    )
    ax.set(
        title="Transformer GAMLP k-hop sensitivity (single seed)",
        xlabel="k-hop (--num-hops)", ylabel="Test accuracy (%)",
    )
    ax.set_xticks(TRANSFORMER_KHOP_VALUES)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()
```

- [ ] **Step 3: Re-run notebook validation and repository syntax checks**

Run the Task 1 validation command, then:

```bash
python3 -m py_compile GAMLP_original/train_gamlp_products.py train_transformer_gamlp_products.py load_dataset.py
```

Expected: both commands exit `0`.

- [ ] **Step 4: Commit**

```bash
git add kaggle-train-both-gamlp.ipynb
git commit -m "visualize transformer k-hop sensitivity"
```
