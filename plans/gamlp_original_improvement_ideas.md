# GAMLP Original Improvement Ideas

## Goal

Improve `GAMLP_original/train_gamlp_products.py` on `ogbn-products` without relying on the current retrieval module, since retrieval-guided GAMLP is not outperforming the original baseline.

The plan follows two steps:

1. Read the GAMLP paper and identify limitations / research gaps.
2. Use those limitations to propose practical improvement methods for this repository.

## Step 1: Paper Understanding

### What GAMLP Solves

The paper argues that many scalable GNNs use a fixed K-hop receptive field for every node. This is weak because nodes have different optimal propagation depths and different receptive-field expansion speeds. Dense-region nodes may become over-smoothed quickly, while sparse-region nodes may need longer-range propagation.

GAMLP addresses this by decoupling graph propagation from model training:

- Precompute multi-hop node features.
- Precompute multi-hop label features when label utilization is enabled.
- Learn node-wise attention over propagation depths.
- Train an MLP-style model on the precomputed features.

The two main feature attention mechanisms are:

- R-GAMLP: recursively compares each hop feature with a weighted history of previous hops.
- JK-GAMLP: builds a multi-hop reference vector, then scores each hop against that reference.

The paper also introduces label utilization:

- Training labels are propagated as label features.
- A last residual connection smooths shallow label features with deep label features to reduce label leakage risk.
- Feature and label branches are combined in the final prediction.

On `ogbn-products`, the paper reports that R-GAMLP and JK-GAMLP outperform scalable baselines, especially when label utilization is used.

### Important Findings From the Paper

- Node-wise attention is the main contribution, not just using many hops.
- Label utilization is very important on `ogbn-products`. In the ablation, removing label usage drops test accuracy substantially.
- The last residual connection for labels matters because raw or shallow propagated labels can leak training labels.
- Deep propagation can still work if the model learns node-wise hop weights, but fixed/global weighting suffers from over-smoothing.
- R-GAMLP and JK-GAMLP are both useful; neither dominates every dataset.
- The method treats propagated node features as fixed after preprocessing, which improves scalability but limits end-to-end adaptation.

## Limitations and Research Gaps

### 1. Static Propagation Operator

The original model uses a fixed mean-normalized adjacency propagation. Once hop features are cached, the model cannot change the graph smoothing behavior.

Research gap: improve propagation quality while keeping GAMLP's scalable preprocessing design.

### 2. Hop Features Are Redundant and Noisy

Adjacent hop features can contain highly overlapping information. Long-hop features may be noisy or over-smoothed for high-degree or homophilous regions, while still useful for sparse nodes.

Research gap: make hop selection more robust than plain attention over all precomputed hops.

### 3. Label Utilization Is Strong but Risky

The paper shows label utilization is a major source of performance. However, pseudo-labels and propagated labels can amplify incorrect predictions, class imbalance, and validation/test distribution bias.

Research gap: improve reliable label utilization rather than only increasing pseudo-label quantity.

### 4. Same Architecture for All Node Types

`ogbn-products` contains different degree regimes and likely different homophily patterns. GAMLP learns node-wise attention, but the same model parameters and loss are used for all nodes.

Research gap: condition the model or training objective on node confidence, degree, homophily, or feature uncertainty.

### 5. Attention Is Not Explicitly Regularized

The attention mechanism is learned only through classification loss. It may overfit to spurious hops or collapse to shallow/deep hops depending on training noise.

Research gap: regularize attention to improve stability and generalization.

### 6. Training Uses Plain Cross Entropy

The current implementation uses standard cross entropy for supervised nodes and KL loss for RLU pseudo-label nodes. It does not directly address class imbalance, calibration, or hard examples.

Research gap: improve optimization and calibration without changing the scalable architecture.

### 7. Limited Diagnostics

The current original script saves metrics and logits, but not attention weights, degree-sliced metrics, confidence histograms, or pseudo-label quality estimates.

Research gap: add diagnostics first so failed ideas can be explained instead of only compared by final accuracy.

## Step 2: Improvement Ideas

### Idea 1: Stronger Label Utilization With Confidence Scheduling

Problem addressed: label utilization is powerful but can amplify pseudo-label errors.

Method:

- Keep the RLU pipeline, but make the pseudo-label threshold stage-dependent.
- Start with a high threshold such as `0.95`.
- Gradually lower it to `0.90` or `0.85` only if validation accuracy improves.
- Weight pseudo-label KL loss by confidence and optionally by class frequency.

Implementation direction:

- Add CLI args:
  - `--threshold-schedule 0.95 0.90 0.85`
  - `--pseudo-class-balance`
  - `--min-pseudo-per-class`
- In each RLU stage, select confident nodes per class instead of globally.

Why it may help:

Global confidence thresholds can mostly select easy majority-class nodes. Per-class selection may improve minority classes and reduce confirmation bias.

Priority: high.

### Idea 2: Degree-Aware Hop Attention Bias

Problem addressed: nodes in dense and sparse regions need different propagation depths.

Method:

- Compute node degree once.
- Add a small degree embedding or degree bucket embedding to the attention scorer.
- Example buckets: `0-2`, `3-5`, `6-10`, `11-25`, `26+`.
- For R-GAMLP, score each hop using `[history, hop_feature, degree_embedding]`.
- For JK-GAMLP, score each hop using `[jk_ref, hop_feature, degree_embedding]`.

Why it may help:

The paper motivates GAMLP using inconsistent receptive-field expansion speed. Degree is a cheap proxy for that expansion speed, but the current attention scorer does not explicitly receive degree.

Priority: high.

### Idea 3: Attention Entropy Regularization

Problem addressed: hop attention may become unstable or collapse to noisy hops.

Method:

- Return hop attention weights from the model during training.
- Add a small entropy regularizer:
  - encourage moderate entropy early in training;
  - reduce or disable it later.
- Alternative: penalize very high attention on the largest hop for high-degree nodes.

Implementation direction:

- Add `--att-entropy-weight`.
- Add `--att-entropy-warmup-epochs`.
- Save average attention per epoch to `attention_metrics.jsonl`.

Why it may help:

This keeps the model from prematurely overusing one propagation scale before the classifier is calibrated.

Priority: medium.

### Idea 4: Hop Dropout / Stochastic Hop Training

Problem addressed: the model may overfit to fixed cached hop features.

Method:

- During training only, randomly drop entire hop representations before attention.
- Keep hop 0 always available.
- Use a small probability such as `0.1` or `0.2`.
- At evaluation, use all hops.

Why it may help:

This is similar to feature-level model ensembling over propagation depths. It can make attention more robust and reduce dependence on one noisy hop.

Priority: medium.

### Idea 5: Multi-Operator Propagation Features

Problem addressed: fixed mean adjacency propagation may be suboptimal.

Method:

Precompute more than one propagation family:

- mean aggregation: current implementation;
- symmetric normalized adjacency: `D^-1/2 A D^-1/2`;
- residual propagation: `alpha * X0 + (1 - alpha) * AX`;
- APPNP/PPR-style propagation with teleport.

Then let GAMLP attend over both hop and operator type.

Simple version:

- Replace current feature list `[X0, X1, ..., XK]` with mixed features:
  - `[mean_X0..mean_XK, sym_X1..sym_XK]`.

Better version:

- Use two-level attention:
  - operator attention;
  - hop attention inside each operator.

Why it may help:

The paper focuses on adaptive depth, but not adaptive propagation operators. Different node regions may need different smoothing behavior.

Priority: high, but more implementation work.

### Idea 6: Correct-and-Smooth Postprocessing

Problem addressed: GAMLP logits may be under-smoothed or miscalibrated even if node features are good.

Method:

- After training, apply Correct and Smooth style postprocessing:
  - Correct residual errors on training nodes.
  - Smooth predictions over the graph.
- Tune correction alpha, smoothing alpha, and number of propagation steps on validation accuracy.

Why it may help:

The GAMLP paper discusses label propagation and compares to Correct & Smooth, but the current original script does not include a postprocessing correction stage. This may be a cheap accuracy gain.

Priority: high.

### Idea 7: Class-Balanced Loss or Logit Adjustment

Problem addressed: `ogbn-products` has many classes and likely class imbalance.

Method:

- Compute class counts on the training split.
- Add optional class-balanced cross entropy.
- Alternative: logit adjustment using class priors.

Implementation direction:

- Add `--loss ce|balanced_ce|logit_adjusted`.
- Add `--logit-adjust-tau`.

Why it may help:

Overall accuracy can hide weak minority-class performance. Better class balancing may improve validation and test accuracy if rare classes are currently underfit.

Priority: medium.

### Idea 8: Mean Teacher / EMA Teacher for RLU

Problem addressed: pseudo-labels from a single checkpoint can be noisy.

Method:

- Maintain an exponential moving average of model weights during each stage.
- Generate teacher logits using the EMA model.
- Use EMA confidence for pseudo-label selection.

Why it may help:

EMA teachers are usually better calibrated and less noisy, which matters when pseudo-labels are propagated into later stages.

Priority: medium.

### Idea 9: Feature Normalization and Hop Normalization Ablation

Problem addressed: precomputed hop features may have different scales across hops.

Method:

- Add optional normalization after each precomputed hop:
  - row L2 normalization;
  - feature-wise standardization;
  - BatchNorm in preprocessing model only.
- Compare with no normalization.

Why it may help:

Attention scores compare representations from different propagation depths. If hop feature scales differ, attention may learn scale artifacts instead of useful receptive-field importance.

Priority: medium.

### Idea 10: Diagnostics Before More Complex Models

Problem addressed: without diagnostics, it is hard to know why an idea works or fails.

Method:

Add analysis outputs to the original script:

- average hop attention by degree bucket;
- validation/test accuracy by degree bucket;
- confidence histogram for train/valid/test;
- pseudo-label count and accuracy estimate on validation by class;
- class-wise validation accuracy;
- best epoch and overfitting gap.

Why it may help:

If retrieval is not outperforming, diagnostics can reveal whether the issue is noise, class imbalance, over-smoothing, or pseudo-label collapse. The same diagnostics will help non-retrieval ideas.

Priority: highest. Do this first.

## Recommended Experiment Order

### Phase 0: Reproduce and Diagnose

1. Run original plain R-GAMLP and JK-GAMLP with fixed seeds.
2. Run original RLU R-GAMLP and JK-GAMLP.
3. Add diagnostics:
   - attention by degree;
   - class-wise accuracy;
   - confidence and pseudo-label statistics.

Expected output:

- A reliable baseline table.
- Evidence about where the model fails.

### Phase 1: Low-Risk Accuracy Improvements

1. Confidence-scheduled RLU.
2. Per-class pseudo-label balancing.
3. Correct-and-Smooth postprocessing.
4. Feature/hop normalization ablation.

These ideas are relatively small changes and directly target paper-identified weaknesses around label use and propagation.

### Phase 2: Architecture Improvements

1. Degree-aware hop attention.
2. Hop dropout.
3. Attention entropy regularization.
4. EMA teacher for RLU.

These change training or model behavior but keep the original GAMLP structure.

### Phase 3: Propagation Improvements

1. Symmetric normalized propagation.
2. Residual propagation.
3. APPNP/PPR-style propagation.
4. Multi-operator attention.

These have the largest potential but also increase cache size and experiment complexity.

## Suggested First Implementation

Start with this minimal set:

1. Add diagnostic exports to `GAMLP_original/train_gamlp_products.py`.
2. Add confidence-scheduled and class-balanced pseudo-label selection for RLU.
3. Add degree-aware attention as an optional flag.
4. Add Correct-and-Smooth postprocessing as an eval-time option.

Suggested CLI flags:

```bash
python GAMLP_original/train_gamlp_products.py \
  --mode rlu \
  --method R_GAMLP \
  --cache-features \
  --save-diagnostics \
  --threshold-schedule 0.95 0.90 0.85 \
  --pseudo-class-balance \
  --degree-aware-attention \
  --correct-smooth
```

## Evaluation Table Template

| Method | Val Acc | Test Acc | Train Time | Notes |
| --- | ---: | ---: | ---: | --- |
| R-GAMLP plain | TBD | TBD | TBD | baseline |
| JK-GAMLP plain | TBD | TBD | TBD | baseline |
| R-GAMLP RLU | TBD | TBD | TBD | strongest original baseline |
| RLU + threshold schedule | TBD | TBD | TBD | safer pseudo-labeling |
| RLU + class-balanced pseudo labels | TBD | TBD | TBD | minority-class focus |
| RLU + degree-aware attention | TBD | TBD | TBD | node-region adaptation |
| RLU + Correct-and-Smooth | TBD | TBD | TBD | postprocessing |
| Multi-operator GAMLP | TBD | TBD | TBD | propagation improvement |

## Main Recommendation

Do not continue optimizing retrieval first. The retrieval module may fail because semantic nearest neighbors are not guaranteed to be label-consistent on `ogbn-products`, and noisy retrieved features can fight against graph-smoothed features.

The most promising non-retrieval path is:

1. improve RLU pseudo-label quality;
2. add diagnostics to understand weak regions;
3. add degree-aware hop attention;
4. test Correct-and-Smooth postprocessing;
5. only then try larger propagation changes.

