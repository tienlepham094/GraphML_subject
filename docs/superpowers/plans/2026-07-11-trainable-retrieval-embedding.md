# Trainable Retrieval Embedding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add joint, periodically refreshed trainable retrieval embeddings to `train_retrieval_gamlp_products.py`.

**Architecture:** The existing script keeps CPU-cached hop features and mini-batch GAMLP training. A new retrieval encoder maps concatenated hop features to normalized embeddings, retrieval is rebuilt from those embeddings at scheduled epochs, and the classifier trains against the latest aggregated retrieval hop features.

**Tech Stack:** Python 3, PyTorch, optional FAISS, torch-sparse, pytest for focused unit tests.

## Global Constraints

- Modify `train_retrieval_gamlp_products.py` only for training behavior.
- Preserve static retrieval behavior when `--trainable-retrieval` is not set.
- Keep existing output artifacts and add retrieval encoder state to checkpoints when enabled.
- Do not add new third-party dependencies.
- Run `python -m py_compile GAMLP_original/train_gamlp_products.py train_retrieval_gamlp_products.py load_dataset.py`.

---

### Task 1: Tests for Trainable Retrieval Utilities

**Files:**
- Create: `tests/test_trainable_retrieval.py`

**Interfaces:**
- Consumes: `RetrievalEmbeddingNet`, `aggregate_retrieved_features`, `should_refresh_retrieval`.
- Produces: executable tests that define expected utility behavior.

- [ ] **Step 1: Write tests**

Create tests that import the training script, instantiate `RetrievalEmbeddingNet`, verify L2-normalized output, verify weighted aggregation over known neighbors, and verify refresh epochs.

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m pytest tests/test_trainable_retrieval.py -q`
Expected: FAIL because the new symbols do not exist yet.

### Task 2: Retrieval Encoder and Aggregation Helpers

**Files:**
- Modify: `train_retrieval_gamlp_products.py`

**Interfaces:**
- Produces:
  - `RetrievalEmbeddingNet(in_feats, hidden, out_feats, n_layers, dropout)`
  - `aggregate_retrieved_features(feats, neighbors, scores, args, logger=None)`
  - `should_refresh_retrieval(epoch, update_every, warmup_epochs)`

- [ ] **Step 1: Implement encoder and helper functions**

Add the encoder after `activation`, normalize outputs with `F.normalize`, extract aggregation code from `compute_retrieval`, and add the refresh schedule helper.

- [ ] **Step 2: Run focused tests**

Run: `python -m pytest tests/test_trainable_retrieval.py -q`
Expected: PASS.

### Task 3: Embedding-Based Retrieval Path

**Files:**
- Modify: `train_retrieval_gamlp_products.py`

**Interfaces:**
- Consumes: `aggregate_retrieved_features`.
- Produces:
  - `compute_retrieval_from_embeddings(emb, feats, args, logger, cache_allowed=False)`
  - `encode_retrieval_embeddings(encoder, feats, batch_size, device)`

- [ ] **Step 1: Refactor retrieval construction**

Make static `compute_retrieval` call `build_retrieval_embedding` then `compute_retrieval_from_embeddings`, preserving cache behavior only for static retrieval.

- [ ] **Step 2: Compile**

Run: `python -m py_compile train_retrieval_gamlp_products.py`
Expected: exit code 0.

### Task 4: CLI, Training Loop, and Checkpoints

**Files:**
- Modify: `train_retrieval_gamlp_products.py`

**Interfaces:**
- Consumes: all helpers from earlier tasks.
- Produces: trainable retrieval CLI and periodic refresh behavior.

- [ ] **Step 1: Add CLI args**

Add `--trainable-retrieval`, `--retrieval-embed-dim`, `--retrieval-encoder-hidden`, `--retrieval-encoder-layers`, `--retrieval-update-every`, `--retrieval-warmup-epochs`, and `--freeze-retrieval-encoder-after`.

- [ ] **Step 2: Wire training**

Build the encoder when enabled, include its parameters in the optimizer, rebuild retrieval at epoch 0 and scheduled epochs, freeze encoder at the configured epoch, and save/load `retrieval_encoder_state`.

- [ ] **Step 3: Verify syntax**

Run: `python -m py_compile GAMLP_original/train_gamlp_products.py train_retrieval_gamlp_products.py load_dataset.py`
Expected: exit code 0.

### Task 5: Final Verification

**Files:**
- Modify: no files unless verification finds a defect.

**Interfaces:**
- Consumes: completed implementation.
- Produces: verified local state.

- [ ] **Step 1: Run tests**

Run: `python -m pytest tests/test_trainable_retrieval.py -q`
Expected: PASS.

- [ ] **Step 2: Run compile check**

Run: `python -m py_compile GAMLP_original/train_gamlp_products.py train_retrieval_gamlp_products.py load_dataset.py`
Expected: exit code 0.
