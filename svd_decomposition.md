# SVD-Based Convolution Decomposition Specification

## 1. Purpose and scope

This specification defines a weight-only, low-rank decomposition for standard dense 2D convolution layers in PyTorch. It covers the mathematical factorization, conversion to two `Conv2d` modules, rank selection, parameter accounting, and validation.

The method applies to convolutions with `groups=1`. Grouped and depthwise convolutions require a group-aware factorization and are out of scope. The decomposition is an approximation when the selected rank is below the matrix rank; fine-tuning may be used to recover task accuracy but is not part of the factorization itself.

This document also specifies compression behavior for the repository's `unet_v3` architecture. Compression is disabled by default and must not alter model state or forward behavior until the SVD settings are enabled.

## 1.1 `unet_v3` compression scope

`UNetV3` is the baseline `InstanSeg_UNet` architecture with GELU activations. It inherits the following dense convolutional structures:

| Area | Source module | Compressible operations |
|---|---|---|
| Encoder | `EncoderBlock` | `conv0` 1x1; `conv1`, `conv2`, `conv3`, `conv4` 3x3 |
| Decoder | `DecoderBlock` | `conv0` and `conv_skip` 1x1; `conv1`, `conv2`, `conv3`, `conv4` 3x3 |
| Final heads | `Decoder.final_block` | one 1x1 output convolution per configured output block |

For `norm="BATCH"` or another normalization type, `conv_norm_act()` may wrap a convolution inside a sequential module. Replace only the inner `nn.Conv2d`; keep the existing `BatchNorm2d`, `InstanceNorm2d`, `GroupNorm`, or activation in exactly the same position.

### 1.1.1 Encoder part-by-part implementation

For each encoder stage:

1. Pooling is not compressed. An `Identity` or `MaxPool2d(2, 2)` remains unchanged.
2. Convert `conv0` from `C_in -> C_out, kernel=1` to:
   - spatial `1x1`: `C_in -> r`
   - pointwise `1x1`: `r -> C_out`
3. Convert `conv1` from `C_in -> C_out, kernel=3` to:
   - spatial 3x3: `C_in -> r`, with the original padding and stride
   - pointwise 1x1: `r -> C_out`, stride 1, padding 0
4. Convert each `conv2`, `conv3`, and `conv4` from `C_out -> C_out, kernel=3` by the same 3x3-to-pair rule.
5. Preserve the residual expression:
   `proj + conv2(main)` and `main_skip + conv4(conv3(main_skip))`.
6. If `shallow=True`, leave `conv2` and `conv3` as `Identity`; they contain no weights.

### 1.1.2 Decoder part-by-part implementation

For each decoder stage:

1. Leave nearest or bilinear upsampling unchanged.
2. Convert `conv0` and optional `conv_skip` 1x1 projections using the dense 1x1 factorization.
3. Convert `conv1`, `conv2`, `conv3`, and `conv4` 3x3 convolutions using the same spatial-plus-pointwise rule as the encoder.
4. Preserve skip-channel selection and residual addition order. The factorization changes only convolution weights and modules.
5. Keep decoder interpolation, skip concatenation/addition, and output reshaping unchanged.

For `UNetV4`, apply the same rules to `conv_attn_skip` and the `attn_gate` 1x1 convolution. For `UNetV5`, apply them to `ImprovedDecoderBlock.attn_conv`, including preserving the existing sigmoid and initialized bias. These variants are listed so the shared implementation does not assume `UNetV3` contains the only `Conv2d` types.

### 1.1.3 Final-head implementation

For every `Decoder.final_block`:

1. Factorize the 1x1 convolution from `layers[-1] -> out_channel`.
2. Keep normalization and activation behavior: final heads use no activation and may use no normalization.
3. Copy the original bias, if present, to the pointwise factor.
4. If the rank pair is not beneficial according to the configured threshold, leave the head unchanged.

The shared 1x1 factorization is eligible, but most 1x1 small heads do not produce parameter savings. The eligibility threshold must decide per layer rather than assuming every 1x1 convolution should change.

## 1.2 Configuration and constructor parameters

All SVD controls are exposed in `config.yaml` under `model`:

```yaml
model:
  svd_compression: false
  svd_rank: null
  svd_mode: "relative_rank"
  svd_relative_rank: 0.5
  svd_target_reduction: null
  svd_min_parameter_reduction: 0.05
```

The constructor should accept the same arguments directly:

```python
model = UNet(
    model_type="unet_v3",
    in_channels=3,
    out_channels=[[2, 2, 1]],
    layers=[32, 16, 8, 4],
    svd_compression=True,
    svd_rank=16,
    svd_mode="fixed_rank",
    svd_relative_rank=0.5,
    svd_target_reduction=None,
    svd_min_parameter_reduction=0.05,
)
```

Parameter semantics:

| Parameter | Type | Meaning |
|---|---|---|
| `svd_compression` | bool | Master switch; `false` preserves the original model exactly |
| `svd_rank` | int or null | Explicit rank for `fixed_rank`; may also be a shape-keyed mapping for per-layer ranks |
| `svd_mode` | string | `fixed_rank`, `relative_rank`, or `target_reduction` |
| `svd_relative_rank` | float | Fraction of `r_max`, in `(0, 1]` |
| `svd_target_reduction` | float or null | Desired weight reduction in `[0, 1)` |
| `svd_min_parameter_reduction` | float | Minimum real reduction required to replace an individual layer |

`fixed_rank` selects `svd_rank`; `relative_rank` selects `floor(svd_relative_rank * r_max)`; `target_reduction` solves for rank using the layer parameter formula. Each selected rank is clamped to `[1, r_max]`. A rank that fails the layer's minimum reduction threshold leaves the original convolution unchanged.

## 2. Weight matricization and truncated SVD

For a dense convolution with weight tensor

```text
W: (C_out, C_in, K_h, K_w)
```

reshape the output-channel dimension as rows and flatten the remaining dimensions in their existing order:

```text
W_m = reshape(W, (C_out, C_in * K_h * K_w))
```

Compute the reduced SVD:

```text
W_m = U diag(S) Vh
```

where `k = min(C_out, C_in * K_h * K_w)`, `U` has shape `(C_out, k)`, `S` has shape `(k,)`, and `Vh` has shape `(k, C_in * K_h * K_w)`. `Vh` is `V^T` for real-valued weights. Retain the first `r` singular components:

```text
A = Vh[:r].reshape(r, C_in, K_h, K_w)
B = U[:, :r] * S[:r]                 # column-wise multiplication
W_m_approx = B @ Vh[:r]
```

The decomposition is exact in exact arithmetic when `r` is the matrix rank; rank `k` reconstructs the matrix up to numerical precision, including when some singular values are zero. A smaller rank produces the truncated-SVD approximation, which minimizes the matrix Frobenius-norm reconstruction error among rank-`r` approximations. This weight-space property does not guarantee a particular output error or task accuracy.

Use `torch.linalg.svd(W_m, full_matrices=False)` (or an equivalent reduced-SVD routine). PyTorch returns `(U, S, Vh)` with singular values in descending order. Because the documented `torch.linalg.svd` dtypes are float/double and complex float/double, compute half-precision or bfloat16 weights in a supported higher-precision dtype, then cast factors back to the layer's dtype. Preserve the layer's device and dtype in the resulting modules.

## 3. Equivalent two-convolution module

For supported `groups=1` layers, replace the original convolution by:

1. A spatial convolution with `C_in` input channels, `r` output channels, and the original `(K_h, K_w)` kernel. Its weight is `A`.
2. A `1 x 1` pointwise convolution with `r` input channels and `C_out` output channels. Its weight is `B`.

The first convolution uses the original stride, padding, dilation, and padding mode. The pointwise convolution uses stride 1, padding 0, dilation 1, and padding mode `zeros`. This preserves the original output spatial shape and boundary behavior for supported PyTorch convolution options. The original `groups` value must be 1; do not silently apply this dense factorization to grouped or depthwise layers.

If the original convolution has a bias, disable bias on the spatial convolution and copy the original bias to the pointwise convolution. If it has no bias, both replacement convolutions have no bias. This places the additive term after the channel mixing and preserves the original affine operation.

The replacement must not move, remove, or duplicate adjacent normalization or activation modules. If a convolution is part of a larger block, replace only that convolution and preserve the surrounding module order.

## 4. Parameter and compute accounting

For `groups=1`, excluding bias, the original convolution has:

```text
P_original = C_out * C_in * K_h * K_w
```

The decomposed pair has:

```text
P_svd = r * (C_in * K_h * K_w + C_out)
```

With bias enabled, both representations have an additional `C_out` bias parameters, so the absolute parameter difference is unchanged. Define weight-only compression ratio and parameter reduction as:

```text
compression_ratio = P_original / P_svd
parameter_reduction = 1 - P_svd / P_original
```

The decomposition reduces parameters only when `P_svd < P_original`. A full-rank factorization is a reconstruction reference, not necessarily a compression: it can use more parameters than the original convolution. Retain the original layer when the requested rank does not meet the configured reduction requirement.

### 4.1 Corrected illustrative example

For `C_in=128`, `C_out=256`, and a `3 x 3` kernel:

```text
P_original = 256 * 128 * 3 * 3 = 294,912
P_svd per rank = 128 * 3 * 3 + 256 = 1,408
```

The supplied example's decomposed parameter counts were too high for the stated formula. Correct values are:

| Rank | Decomposed weights | Parameter reduction |
|---:|---:|---:|
| Original | 294,912 | 0% |
| 128 | 180,224 | 38.89% |
| 64 | 90,112 | 69.44% |
| 32 | 45,056 | 84.72% |
| 16 | 22,528 | 92.36% |

Here `r_max = min(256, 128 * 3 * 3) = 256`. A full-rank factorization at rank 256 uses 360,448 weights, which is 22.22% more than the original. Therefore, a rank value alone does not determine the compression percentage; channel and kernel dimensions matter.

For an output with spatial dimensions `H_out x W_out`, the leading multiply-accumulate counts per example are approximately:

```text
Original: H_out * W_out * C_out * C_in * K_h * K_w
Pair:     H_out * W_out * r * (C_in * K_h * K_w + C_out)
```

Fewer parameters or MACs do not guarantee lower wall-clock latency. Measure runtime on the target hardware; the extra operator and intermediate activation can offset arithmetic savings.

## 5. Rank selection

Always use:

```text
r_max = min(C_out, C_in * K_h * K_w)
1 <= r <= r_max
```

### 5.1 Fixed relative rank

For a relative-rank fraction `alpha` in `(0, 1]`, set:

```text
r = max(1, floor(alpha * r_max))
```

Suggested experiment values are `100%, 75%, 50%, 35%, 25%, 15%, 10%`. The 100% setting means rank `r_max`; include it to check reconstruction, but compare it with the original layer because the factorized form may be larger.

### 5.2 Fixed parameter-reduction target

For a desired weight reduction fraction `q` in `[0, 1)`, derive the largest integer rank that meets or exceeds the target reduction:

```text
r_target = floor((1 - q) * P_original
                 / (C_in * K_h * K_w + C_out))
```

Clamp `r_target` to `r_max` only after checking whether the target is feasible. A target is infeasible if it requires `r < 1` or if even rank 1 cannot attain it. Infeasible targets must be reported; retain the original layer rather than silently claiming the target was achieved. Suggested targets for experiments are `25%, 50%, 70%, 80%, 90%`.

For either strategy, record the selected rank, actual parameter count, and achieved reduction per layer. A network-wide target must be evaluated using aggregate parameter counts, not by assuming the same rank fraction gives the same reduction for every layer.

## 6. Layer eligibility and conversion procedure

For each candidate convolution:

1. Confirm it is a supported `Conv2d` with `groups=1`.
2. Read its weight shape and convolution options; compute `r_max` and the selected rank.
3. Check actual parameter savings against the configured minimum reduction. If no meaningful reduction is obtained, leave the layer unchanged and report why.
4. Compute the reduced SVD from the detached weight matrix. Do not modify the source weight in place.
5. Construct the two replacement convolutions with matching device and dtype, original spatial-convolution options, and the bias handling in Section 3.
6. Copy `A` and `B` into the new modules. If training will continue, leave their parameters trainable unless the caller explicitly requests otherwise.
7. Preserve the parent model's module placement and the rest of the model's forward behavior.
8. Record per-layer before/after parameter counts, chosen rank, reduction, and any skipped-layer reason.

SVD changes parameter names and shapes, so checkpoints for the original architecture are not directly interchangeable with the decomposed architecture. Save the compressed model architecture/configuration together with its state dictionary.

## 7. Validation requirements

Before using a converted model:

- **Full-rank equivalence:** Convert a supported convolution at `r=r_max`; compare outputs against the original for representative inputs, with and without bias, using dtype-appropriate tolerances.
- **Convolution options:** Verify output shapes and numerical agreement with non-default stride, padding, dilation, and supported padding modes.
- **No-bias behavior:** Verify both replacement convolutions omit bias when the source has none.
- **Rank bounds:** Reject ranks below 1 or above `r_max`; handle relative ranks that would otherwise round down to zero.
- **Groups:** Confirm grouped/depthwise convolutions are rejected or skipped with an explicit reason.
- **Parameter accounting:** Compare actual parameter counts with the formulas, including bias when reporting total parameters.
- **Approximation:** For truncated ranks, report weight reconstruction error and evaluate validation quality; do not treat low weight error as a substitute for task-level evaluation.
- **Performance:** Benchmark the converted model on the intended device and input sizes. Do not infer speedup solely from parameter reduction.

Fine-tune the converted network when validation quality requires it. Record the evaluation dataset, baseline metrics, compressed metrics, and fine-tuning configuration so accuracy/size trade-offs are reproducible.

## 8. Online source check

The statements above were checked against the following online primary sources:

- [PyTorch `Conv2d` documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html) documents the convolution weight shape, `stride`, `padding`, `dilation`, `groups`, `bias`, `padding_mode`, and output-shape behavior. This supports the layer-shape and option-preservation requirements; its grouped-weight shape also motivates restricting this specification to `groups=1`.
- [PyTorch `torch.linalg.svd` documentation](https://docs.pytorch.org/docs/2.15/generated/torch.linalg.svd.html) defines the reduced SVD, `Vh` return value, descending singular values, supported dtypes, and numerical non-uniqueness. This supports the decomposition and implementation details.
- Denton et al., [*Exploiting Linear Structure Within Convolutional Networks for Efficient Evaluation*](https://arxiv.org/abs/1404.0736), and Jaderberg et al., [*Speeding up Convolutional Neural Networks with Low Rank Expansions*](https://arxiv.org/abs/1405.3866), establish low-rank convolutional approximations as a neural-network efficiency approach. Their specific decompositions are not identical to the output-channel-by-flattened-kernel matricization specified here.

The example's original parameter count and the formula for `P_svd` were recomputed directly. That check identifies and corrects all four supplied decomposed counts and reductions in Section 4.1.
