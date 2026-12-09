# SVD Compression Configuration Description

This document describes the SVD convolution compression hyperparameters exposed in `config.yaml` (under `model:`) and in the `UNet` / `InstanSegModel` constructors.

---

## 1. `svd_compression` (`bool`, default `false`)

- **What it controls:** Master on/off switch for SVD factorization across all eligible dense `Conv2d` (`groups=1`) layers.
- **When to use:** Set to `true` when you want to reduce parameter count and model size, or evaluate low-rank compression on `unet_v3`.
- **When NOT to use:** Keep `false` for baseline runs, or when you need exact weight-name compatibility with uncompressed checkpoints (since SVD replaces each `Conv2d` with a `spatial` + `pointwise` pair).

---

## 2. `svd_mode` (`str`, default `"relative_rank"`)

- **What it controls:** Selects the rule used to choose the rank $r \in [1, r_{\max}]$ for each layer, where $r_{\max} = \min(C_{\text{out}}, C_{\text{in}} \cdot K_h \cdot K_w)$.
- **Options:**
  - `"relative_rank"` — scales rank proportionally to each layer's $r_{\max}$.
  - `"fixed_rank"` — uses a single integer rank (or a per-shape dict) for every layer.
  - `"target_reduction"` — solves for the largest rank that meets a desired per-layer weight reduction fraction.
- **When to use each:**
  - Use `"relative_rank"` as your default for quick experiments across different channel widths.
  - Use `"target_reduction"` when you have a specific compression budget (e.g. 50% or 70% fewer weights per layer).
  - Use `"fixed_rank"` when you want exact control over the bottleneck rank, especially with a shape-keyed dictionary.
- **When NOT to use:** Avoid `"fixed_rank"` with a single integer across a network with widely varying layer sizes (a rank that compresses a 256-channel layer well may be too small or larger than $r_{\max}$ for a 16-channel layer).

---

## 3. `svd_relative_rank` (`float` in `(0, 1]`, default `0.5`)

- **What it controls:** Used when `svd_mode="relative_rank"`. Sets $r = \max(1, \lfloor \text{svd\_relative\_rank} \cdot r_{\max} \rfloor)$.
- **When to use:** Good for sweeping compression levels (e.g., `0.75`, `0.5`, `0.25`, `0.15`).
- **When NOT to use:**
  - Do not set `1.0` expecting compression — rank $r_{\max}$ is full-rank reconstruction and uses **more** parameters than the original `Conv2d` (so `svd_min_parameter_reduction` will skip it).
  - Ignored when `svd_mode` is `"fixed_rank"` or `"target_reduction"`.

---

## 4. `svd_rank` (`int | dict | null`, default `null`)

- **What it controls:** Used when `svd_mode="fixed_rank"`. Directly sets $r$ (clamped to $[1, r_{\max}]$), or looks up $r$ per layer shape `(C_in, C_out, K_h, K_w)` if a `dict` is provided.
- **When to use:** When you know the exact rank you want for a layer or specific layer shapes.
- **When NOT to use:** When `svd_mode` is `"relative_rank"` or `"target_reduction"` (it is ignored). Also avoid a single large integer if the model has small layers, as it will either be clamped or fail the reduction threshold.

---

## 5. `svd_target_reduction` (`float` in `[0, 1)` or `null`, default `null`)

- **What it controls:** Used when `svd_mode="target_reduction"`. Specifies the desired per-layer weight reduction fraction $q$ (e.g., `0.5` = at least 50% fewer weights). Computes the largest integer $r$ that satisfies $1 - P_{\text{svd}} / P_{\text{original}} \ge q$.
- **When to use:** When you want consistent per-layer parameter savings (e.g., `0.25`, `0.5`, `0.7`).
- **When NOT to use:**
  - Do not set it too aggressively (e.g., `0.95`) on small layers (`1x1` convs or narrow channels): if even $r=1$ cannot achieve $q$, the target is infeasible and that layer is skipped unchanged.
  - Ignored when `svd_mode` is `"relative_rank"` or `"fixed_rank"`.

---

## 6. `svd_min_parameter_reduction` (`float`, default `0.05`)

- **What it controls:** The minimum actual weight reduction required to replace a layer. If decomposing a layer saves less than this fraction (e.g., `< 5%`), the original `Conv2d` is kept unchanged.
- **When to use:** Keep at `0.05` (or higher) in normal runs so small `1x1` heads or near-full-rank layers are not replaced with two convolutions that add runtime overhead without meaningful parameter savings.
- **When NOT to use:** Set to `0.0` (or negative) **only** if you are running a full-rank ($r = r_{\max}$) equivalence/reconstruction test and want every eligible layer decomposed regardless of parameter growth.

---

## 7. `ranking_strategy` (`str`, default `"pre-training"`)

- **What it controls:** Controls *when* SVD compression is applied relative to training and evaluation (only active when `svd_compression=true`):
  - `"post-training"` — trains an uncompressed model for `epochs` epochs, evaluates it on the test set, compresses it with SVD, and evaluates the compressed model on the test set again.
  - `"fine-tuned"` — trains an uncompressed model for `epochs` epochs, compresses it with SVD, fine-tunes the compressed model for `ft_epochs` epochs at learning rate `ft_lr`, and evaluates on the test set.
  - `"pre-training"` — compresses the model first, then trains it from scratch for `epochs` epochs.
- **When to use each:**
  - Use `"fine-tuned"` for best accuracy at high compression (e.g., 50%+ reduction), as it decomposes learned weights and recovers truncation error.
  - Use `"post-training"` to measure the immediate accuracy drop caused by SVD without fine-tuning.
  - Use `"pre-training"` to train a low-rank architecture from random initialization.
- **When NOT to use:** Ignored when `svd_compression=false`. Avoid `"post-training"` if you need production accuracy at aggressive compression without fine-tuning.

---

## 8. `ft_epochs` (`int`, default `5`)

- **What it controls:** Number of post-compression fine-tuning epochs run when `ranking_strategy="fine-tuned"`.
- **When to use:** Set to a small number of epochs (e.g., `3`–`10`) to let the factorized `spatial` and `pointwise` weights adapt after SVD truncation.
- **When NOT to use:** Ignored when `ranking_strategy` is `"pre-training"` or `"post-training"`, or when `svd_compression=false`.

---

## 9. `ft_lr` (`float`, default `0.0001`)

- **What it controls:** Learning rate used by `AdamW` during the post-compression fine-tuning phase when `ranking_strategy="fine-tuned"`.
- **When to use:** Use a smaller learning rate than initial training (e.g., `1e-4` vs `1e-3`) so fine-tuning refines the decomposed factors without destabilizing learned features.
- **When NOT to use:** Ignored when `ranking_strategy` is `"pre-training"` or `"post-training"`, or when `svd_compression=false`.

---

## Recommended Workflow

For best task accuracy, train the uncompressed model first, apply SVD compression to the trained weights, and then run a short post-compression fine-tuning pass to recover any accuracy lost from low-rank truncation.
