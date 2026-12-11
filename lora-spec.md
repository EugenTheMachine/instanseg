# Specification: LoRA adapters for the InstanSeg `unet_v3` encoder

## 1. Purpose

This document specifies two implementation units:

1. `LoRAConv2D`, a drop-in convolution wrapper that adds a low-rank residual update to one PyTorch convolution.
2. `LoRAEncoder`, an encoder with the exact stage and skip architecture of `UNetV3`.

The implementation is for parameter-efficient fine-tuning of pretrained InstanSeg weights. It must preserve the original model's forward behavior at initialization, enable training with only adapter parameters and selected normalizer parameters as trainable, and merge adapters into ordinary `nn.Conv2d` weights for deployment without extra inference operators.

This specification applies to the current codebase in `instanseg/utils/models/InstanSeg_UNet.py`. It is about the encoder only. The decoder and output heads remain ordinary `nn.Conv2d` modules unless a future experiment adds adapters to them explicitly.

## 2. Scope and non-goals

### In scope

- Replacing convolutional operators in `LoRAEncoder`.
- Reusing the `UNetV3` encoder layout and skip ordering.
- Supporting frozen pretrained weights.
- Supporting ordinary and 1×1 convolutions.
- Training in an unmerged state.
- Evaluation, export, and test-time merging.
- Checkpointing, unmerging, and reloading.

### Out of scope

- Modifying pooling, `ReLU`, `GELU`, or residual additions.
- LoRA adapters in decoder blocks.
- LoRA adapters in the instance-position MLP or output heads.
- Replacing `BatchNorm2d` with an adapter or compressing normalizer parameters.
- Low-rank decomposition of max pooling or upsampling.
- Training-only dynamic rank allocation.

## 3. Current `unet_v3` architecture

`UNetV3` is an `InstanSeg_UNet` variant with GELU activations:

- Factory name: `unet_v3`
- Encoder class: `InstanSeg_UNet.encoder`
- Encoder block class: `EncoderBlock`
- Default feature widths: `32, 64, 128, 256`
- Default input-to-output shape:
  - stage 0: `C_in -> 32`
  - stage 1: `32 -> 64`, resolution `/2`
  - stage 2: `64 -> 128`, resolution `/4`
  - stage 3: `128 -> 256`, resolution `/8`
- Resolution divisibility: `2 ** (number_of_encoder_stages - 1)`

The stage order in `InstanSeg_UNet.__init__` is created by reversing the supplied `layers` list:

```text
layers=[256,128,64,32]
internal_layers=[32,64,128,256]
```

Each `EncoderBlock` is composed as follows:

```text
x
  -> MaxPool2d(2,2)        # only stages 1-3
  -> conv0: Conv2d(1x1)
  -> conv1: Conv2d(3x3)
  -> residual: proj + conv2(conv1 output)
  -> conv3: Conv2d(3x3)
  -> conv4: Conv2d(3x3)
  -> residual: residual + conv4(conv3(residual))
```

The current implementation contains no LoRA-specific modules. It builds the convolution/normalization/activation sequences through `conv_norm_act()`. `LoRAEncoder` must therefore preserve this graph exactly while changing eligible `Conv2d` leaves to `LoRAConv2D`.

## 4. `LoRAConv2D`

### 4.1 Placement

`LoRAConv2D` should wrap or subclass `nn.Conv2d`. It should retain the original convolution's public attributes and state-dict key shape as far as practical:

- `in_channels`
- `out_channels`
- `kernel_size`
- `stride`
- `padding`
- `dilation`
- `groups`
- `bias`
- `weight`
- `bias`

The recommended implementation is an `nn.Conv2d` subclass. If subclassing is not desired, expose the original convolution as `base_conv` and document the matching state-dict migration. Subclassing is preferred because existing pretrained checkpoint keys such as `encoder.0.conv1.0.weight` remain unchanged.

The adapter tensors are additional:

- `lora_A`
- `lora_B`
- `rank`
- `alpha`
- `merged`

### 4.2 Rank and scaling

For a base convolution with weight shape:

```text
W: (out_channels, in_channels / groups, kernel_height, kernel_width)
```

use:

```text
r in [1, min(in_channels, out_channels)]
scale = alpha / r
```

When a rank sweep is performed, start with `rank=4` and test `2, 4, 8, 16` for 3×3 encoder convolutions. For 1×1 convolutions, rank should not normally exceed `min(in_channels, out_channels)`. Ordinary ConvLoRA is expected to be sufficient for 1×1 layers; there is no spatial factorization benefit from decomposing the kernel further.

The rank and scale must be stored in checkpoints. `alpha` may be omitted from state dict as a scalar configuration value, but the effective behavior must remain reproducible. Persisting it is safer.

### 4.3 3×3 convolution formulation

For an ordinary convolution with `groups == 1`, an update is parametrized as:

```text
DeltaW[o,c,h,w] = sum_k B[o,k] * A[k,c,h,w]
```

where:

```text
A: (r, in_channels, kernel_height, kernel_width)
B: (out_channels, r, 1, 1)
```

During training, the branch must run as two convolutions:

```text
adapter_output = B(A(x))
return base_conv(x) + scale * adapter_output
```

The first convolution, `lora_A`, has:

- the original kernel size
- the original stride
- the original padding
- the original dilation
- `groups=1`
- no bias

The second convolution, `lora_B`, has:

- kernel size `1`
- stride `1`
- padding `0`
- dilation `1`
- no bias

This retains the spatial and channel geometry of the original convolution. It also avoids materializing a full kernel every forward pass.

### 4.4 1×1 convolution formulation

For `kernel_size == (1,1)`, use standard matrix LoRA:

```text
A: (r, in_channels, 1, 1)
B: (out_channels, r, 1, 1)
```

There is no `3×3 -> 1×1` stack to add. The two factors are themselves two 1×1 convolutions.

The effective 1×1 weight is:

```text
DeltaW[o,c,0,0] = sum_k B[o,k,0,0] * A[k,c,0,0]
```

or, equivalently:

```text
DeltaW_flat = B.weight[:, :, 0, 0] @ A.weight[:, :, 0, 0]
```

For a 1×1 conv with `in=256`, `out=256`, and `r=8`, the update has `2 * 256 * 8 = 4096` parameters plus any bias policy. This is preferable to inventing a larger spatial factorization.

### 4.5 Initialization

Initialization must ensure:

```text
model_before_training == pretrained_model
```

numerically, apart from floating-point differences.

Required initialization:

1. Copy the original pretrained convolution weight and bias into the base convolution.
2. Initialize `lora_A` from a Kaiming-uniform distribution compatible with the original Conv2d.
3. Initialize `lora_B.weight` exactly to zeros.
4. Freeze all base-convolution parameters:
   - `weight.requires_grad_(False)`
   - `bias.requires_grad_(False)` when present
5. Leave only `lora_A.weight` and `lora_B.weight` trainable.

The first forward pass must satisfy:

```text
LoRAConv2D(x) == base_conv(x)
```

because `lora_B` initially contributes zero.

An alternative PiSSA or SVF initialization is not part of the base implementation. It may be a separate experiment.

### 4.6 Forward-mode behavior

The wrapper has two explicit modes:

```text
merged = false: base_conv(x) + scale * lora_B(lora_A(x))
merged = true:  base_conv(x)                    # base weight already includes DeltaW
```

The implementation must not leave stale adapters when switching modes.

In unmerged mode:

- `weight` remains frozen and unmodified.
- `A` and `B` are used for gradients.
- The adapter branch follows the module's `dtype`, `device`, autocast, and gradient mode.

In merged mode:

- `A` and `B` must not participate in forward computation.
- `weight` contains `W + scale * DeltaW`.
- `bias` remains exactly the base bias.
- `training` and `eval` status do not by themselves decide whether merging is allowed.

### 4.7 Compose and merge

Composition must produce the same 4D tensor shape as the base weight:

```text
DeltaW = einsum("or,rchw->ochw", B, A)
DeltaW = scale * DeltaW
```

where `B` is viewed as `(out_channels, rank)`, and `A` is `(rank, in_channels, kernel_height, kernel_width)`.

For an implementation that prefers matrices:

```text
DeltaW_flat = scale * (
    B.weight.reshape(out_channels, rank)
    @ A.weight.reshape(rank, in_channels * kernel_height * kernel_width)
)
DeltaW = DeltaW_flat.reshape_as(self.weight)
```

These calculations are mathematically equivalent. The einsum form is preferred for clarity and avoids a user-visible reshape dependence.

For merge:

```text
if merged:
    return

delta = compose_lora_weight()
with torch.no_grad():
    original_dtype = weight.dtype
    weight_fp32 = weight.detach().float() + delta.detach().float()
    weight.copy_(weight_fp32.to(dtype=original_dtype))
merged = True
```

FP32 composition is required when the original and adapter weights are float32 or float16/bfloat16 mixed precision. The copy back should preserve the original parameter dtype.

For unmerge:

```text
if not merged:
    return

delta = compose_lora_weight()
with torch.no_grad():
    weight_fp32 = weight.detach().float() - delta.detach().float()
    weight.copy_(weight_fp32.to(dtype=original_dtype))
merged = False
```

Unmerge is needed for switching an exported or merged model back to trainable mode. It must subtract the same composed update, not the original factor product rounded at a different precision.

### 4.8 Merge invariants

Before and after merge, the module must satisfy:

```text
max_abs_error(unmerged_output - merged_output) < tolerance
```

For float32, use a starting tolerance of `1e-5` to `1e-4`; float16 and CPU/GPU kernels may require a less strict tolerance. Merge must not change:

- stride
- padding
- dilation
- bias
- channel layout
- output shape
- groups

### 4.9 Unsupported geometry

The initial implementation must:

- support `groups == 1`;
- support any positive 1D or 2D kernel size;
- support stride, padding, and dilation that are identical on base and adapter;
- reject merging if `groups != 1`;
- reject a rank greater than `min(in_channels, out_channels)`.

Depthwise and grouped convolutions are not ordinary LoRA-compatible. They require a separate per-group decomposition and must not silently use the standard 2D factorization.

The current `unet_v3` encoder does not use depthwise or grouped convolutions, so this limitation does not affect the primary encoder implementation.

### 4.10 Bias handling

The existing `conv_norm_act()` function sets convolution bias based on normalization:

- if no normalizer is used, `bias=True`;
- otherwise, `bias=False`.

`LoRAConv2D` must preserve this rule. Bias is never decomposed. It remains frozen in LoRA-PEFT mode and is included in its base module.

If a bias-enabled convolution is merged, only the weight changes. The bias is unchanged.

## 5. `LoRAEncoder`

### 5.1 Constructor

Suggested public API:

```python
LoRAEncoder(
    in_channels=3,
    layers=[256, 128, 64, 32],
    norm="BATCH",
    act="GELU",
    rank=4,
    alpha=None,
)
```

Recommended defaults:

- `rank=4`
- `alpha=rank`
- `act="GELU"` to match `unet_v3`
- `norm="BATCH"`
- 1×1 rank: also `rank`, unless explicitly overridden

The class should be independent of the decoder and output heads but return enough information for a decoder to consume:

```python
bottleneck, skips = encoder(x)
```

The return contract should match the existing `InstanSeg_UNet.forward()` use:

- `bottleneck`: lowest-resolution feature map
- `skips`: stage outputs except the bottleneck, ordered shallowest to deepest

For the default four-stage encoder:

```text
skips = [stage_32, stage_64, stage_128]
bottleneck = stage_256
```

### 5.2 Exact stage layout

`LoRAEncoder` must implement the same stage graph as `UNetV3`:

1. Reverse `layers` before building the internal stages.
2. Build stage 0 without pooling.
3. Build stages 1–3 with max pooling.
4. Run every stage and append a skip for stages except the final stage.
5. Validate input as a 4D NCHW floating-point tensor.
6. Require height and width divisible by `2 ** (len(stages) - 1)`.

The stage 0 block must accept `in_channels` and output `internal_layers[0]`. Later blocks must accept `internal_layers[i]` and output `internal_layers[i+1]`.

`LoRAEncoder` must preserve `EncoderBlock` residual connections and activation order.

### 5.3 Convolution replacement policy

For the encoder, replace eligible `nn.Conv2d` leaves with `LoRAConv2D`:

| Module | Replace? | Adapter form |
|---|---|---|
| `conv0`, 1×1 projection | Yes | Standard 1×1 LoRA |
| `conv1`, 3×3 input projection | Yes | `A` as 3×3, `B` as 1×1 |
| `conv2`, 3×3 residual branch | Yes | `A` as 3×3, `B` as 1×1 |
| `conv3`, 3×3 residual branch | Yes | `A` as 3×3, `B` as 1×1 |
| `conv4`, 3×3 residual branch | Yes | `A` as 3×3, `B` as 1×1 |
| `MaxPool2d` | No | No parameters |
| `BatchNorm2d` | No | Tuned separately by policy |
| `GELU/ReLU/SiLU` | No | No parameters |

The helper function that creates convolution/normalization/activation sequences should accept a flag or factory:

```python
conv_factory = LoRAConv2D
```

The existing pretrained architecture is first created by `UNetV3`, then the matching encoder is wrapped or reconstructed. It must not change the 1×1/3×3 kernel shapes, padding, stride, residual graph, or skip graph.

### 5.4 Loading pretrained weights

The preferred load path is:

1. Instantiate a normal `UNetV3` with matching configuration.
2. Load the standard pretrained state dict.
3. Instantiate `LoRAEncoder` with matching configuration.
4. Copy matching base tensors into the LoRA encoder:
   - `weight`
   - `bias`, if present
5. Leave all `lora_A` and `lora_B` tensors at the required initialization.
6. Freeze base tensors.

An alternate direct state-dict load may replace encoder `Conv2d` modules only. Direct loading must:

- accept keys ending in `.weight` and `.bias` for ordinary pretrained convolutions;
- ignore or initialize `.lora_A.weight` and `.lora_B.weight`;
- fail clearly when encoder stage/channel shape is incompatible;
- never silently initialize missing base weights to random values.

The adapter state dict is expected to contain all pretrained base weights as well. This supports recovery and avoids an external base-weight sidecar. For a compact adapter-only artifact, provide an explicit export containing only:

```text
lora_A.weight
lora_B.weight
rank
alpha
encoder stage configuration
```

The artifact format must identify the source base model and state-dict compatibility version.

### 5.5 Which parameters train

At adapter setup time:

| Parameter group | Default |
|---|---|
| Encoder LoRA `A` and `B` | Train |
| Encoder base convolution weights | Freeze |
| Encoder convolution biases | Freeze |
| `BatchNorm2d.gamma` | Train or policy-controlled |
| `BatchNorm2d.beta` | Train or policy-controlled |
| `BatchNorm2d.running_mean/var` | Freeze in fine-tuning |
| Num batches tracked | Freeze |
| Decoder and heads | Freeze in a pure encoder-LoRA run |

The default few-shot experiment should use frozen running statistics. Set `BatchNorm2d.eval()` or, more precisely, freeze the running-stat update path during training. This is not the same as forcing the entire encoder to eval: LoRA tensors must remain in training mode and gradients must still flow.

Optional normalizer policies:

- **BN-only:** freeze all LoRA tensors and train only `gamma` and `beta`.
- **Encoder-LoRA:** freeze base weights and train LoRA plus selected BN parameters.
- **Full fine-tune:** base weights train, adapters optionally added, BN policy as separate configuration.
- **AdaBN:** recalculate frozen statistics on unlabeled target images and do not train adapters.

## 6. Training-time behavior

During gradient updates:

1. Pretrained base convolution weights are fixed.
2. `LoRAConv2D.forward()` computes the branch output from `A` and `B`.
3. The base output and scaled adapter output are added.
4. BatchNorm, activation, pooling, residual connections, and the unchanged decoder receive exactly the standard tensors.
5. Gradients flow through `A` and `B`, but not through the frozen base weight.
6. The effective weight is **not** written into `weight` during ordinary training.

This state can be represented as:

```text
W_eff(x) = W_base(x) + scale * B(A(x))
```

For a 3×3 followed by 1×1 branch, the composition is:

```text
DeltaW[o,c,h,w] = sum_r B[o,r] * A[r,c,h,w]
```

No separate sum of "3×3 weights and 1×1 weights" is performed. The 1×1 convolution is part of the 3×3 rank factorization and is composed first, conceptually, before being added to the base weight.

An implementation may instead compute `W_eff = W + scale * compose(A,B)` on every step. This is optional and must be benchmarked. The branch form is the default because it requires no full-resolution effective weight and is the closest match to the existing module graph.

### 6.1 Initialization regression

For every adapted convolution:

```text
output_before_adaptation
    ~= base_output
```

on the first optimizer step.

Any nonzero residual difference must be zero by initialization, not corrected by the decoder or loss.

### 6.2 Optimizer

The optimizer must include only trainable parameters. A valid optimizer construction iterates `model.parameters()` and skips `requires_grad=False` automatically.

Rank, alpha, and initialization must be included in experiment configuration. It is recommended to use one learning rate for `A` and `B` initially. `LoRA+` or other separate learning-rate recipes are later experiments.

### 6.3 Gradient checkpointing

The branch may be used with existing gradient/checkpoint tooling. Adapter factors must remain in the computation graph in unmerged mode. An implementation must not detach or merge factors before a backward pass.

## 7. Evaluation, test, and inference-time behavior

The environment can be in any of three states:

| State | Forward | Behavior |
|---|---|---|
| Train, unmerged | base + branch | Gradients enabled |
| Eval, unmerged | base + branch | No gradients typically |
| Eval, merged | base only | Zero adapter overhead |

An explicit `merge_adapters()` call is required before test/export if deployment-time merging is requested.

### 7.1 Merge once

At test or export:

1. Switch the model to `eval()`.
2. Freeze/update policy before merge.
3. Call `model.merge_lora()`.
4. Verify merge equivalence on representative inputs.
5. Save or serve the merged model.

After merge:

- `lora_A` and `lora_B` remain as tensors for reversibility.
- `forward()` does not execute the adapter branch.
- all adapter computation and extra memory have been removed from the inference graph.
- `Conv2d` weights contain the fine-tuned updates.
- the model can execute in the ordinary InstanSeg/UNet architecture.

`merge_lora()` must process every `LoRAConv2D` in the encoder exactly once. It must be idempotent.

### 7.2 Test-time behavior before first merge

If test images are processed before the first merge, the model must remain in unmerged mode and continue to use:

```text
base_conv(x) + scale * B(A(x))
```

This is a valid test-time state. It is slower and uses more memory but is numerically equivalent to the merged state.

The first merge may be performed after training and before test-time batching; it must not alter the test output beyond numeric precision.

### 7.3 Test-time augmentations

InstanSeg already supports flip/rotation test-time augmentation. Each augmented forward uses the same effective weights. Merging must occur once before TTA loops, not once per augmentation.

### 7.4 BatchNorm at test time

With running statistics frozen during fine-tuning, test forward uses the frozen/pretrained or intentionally recalibrated running mean and variance.

The adapter must be merged before optional Conv2d+BatchNorm export fusion. The exact fusion sequence is:

```text
merge ConvLoRA into Conv2d
then, optionally, fuse Conv2d + BatchNorm
```

Do not fuse Conv2d and BatchNorm and then merge LoRA afterward unless the implementation explicitly derives and applies the corresponding affine transformation.

### 7.5 Unmerge for resumed training

`unmerge_lora()` restores the original pretrained weight plus no residual update:

1. Switch each module to unmerged mode.
2. Subtract the composed adapter update from the current base weight.
3. Set `merged=False`.
4. Re-enable the optimizer with `A` and `B` trainable.

This operation must be performed before continuing optimization on a model that was merged. Calling `train()` alone must not merge or unmerge automatically.

## 8. 1×1 merge efficiency

Ordinary LoRA is the preferred decomposition for 1×1 convolutions.

For 1×1 convolution:

```text
DeltaW = B @ A
```

This requires:

```text
out * rank + rank * in
```

parameters for the update.

Example for `256 -> 256`:

```text
rank=8: 256*8 + 8*256 = 4096 update parameters
base conv: 256*256 = 65536 parameters
```

The 1×1 LoRA has a compression ratio of approximately `16.0x` at `r=8`.

For 1×1 merge in float32:

```text
base_weight += (alpha/rank) * (B[:, :, 0, 0] @ A[:, :, 0, 0]).reshape(1,1)
```

No 3×3 factors or spatial tensor should be created.

## 9. Checkpoint and state-dict contract

A training checkpoint must include:

- complete `model_state_dict`;
- adapter rank and alpha, or configuration in the checkpoint;
- `merged` status for every adapter;
- optimizer state;
- scheduler state;
- scaler state;
- RNG state, if existing checkpoint code uses it;
- `BN` running statistics;
- whether `running_mean/var` updates were enabled.

The recommended policy:

- **Unmerged checkpoint:** save before merge for resumable PEFT training.
- **Merged checkpoint:** save for test/export and denote `merged=true`.
- **Adapter-only checkpoint:** save only `lora_A`, `lora_B`, rank, alpha, and configuration.

Loading an unmerged checkpoint must restore `A`, `B`, base weights, and `merged=false`.

Loading a merged checkpoint must restore merged base weights and `merged=true`. A subsequent `unmerge_lora()` must not be possible unless the original base weights and factors are available together.

Do not merge into a base checkpoint and overwrite it in place unless explicitly creating a deployment artifact.

## 10. Implementation structure

Recommended locations:

```text
instanseg/utils/models/LoRAConv2D.py
instanseg/utils/models/LoRAEncoder.py
```

Or, for an initial patch:

```text
InstanSeg_UNet.py
  LoRAConv2D
  LoRAEncoderBlock
  LoRAEncoder
```

The implementation must not change `UNetV3` state-dict keys unless LoRA modules are explicitly enabled. Keep it opt-in.

Utilities to add:

```text
apply_lora_to_encoder(base_encoder, rank, alpha)
merge_lora(model)
unmerge_lora(model)
iter_lora_convolutions(model)
freeze_lora_base_weights(model)
```

## 11. API behavior

### 11.1 LoRAConv2D

Required methods:

```python
forward(x)
compose_delta_weight()
merge_weights()
unmerge_weights()
get_lora_parameters()
extra_repr()
```

Recommended aliases:

```python
merge() -> LoRAConv2D
unmerge() -> LoRAConv2D
```

Aliases must be idempotent.

### 11.2 LoRAEncoder

Required methods:

```python
forward(x) -> (bottleneck, skips)
merge_lora()
unmerge_lora()
set_lora_trainable(lora=True, base=False)
get_lora_state_dict()
load_pretrained_encoder(source_state_dict)
```

Required properties:

```text
in_channels
layers
norm
act
rank
alpha
encoder
```

## 12. Testing requirements

### 12.1 Architecture tests

- `UNetV3` still produces exactly the existing state-dict structure when LoRA is disabled.
- `LoRAEncoder` stage widths match `[32,64,128,256]` for the default configuration.
- It returns four stages in the existing stage/skip contract.
- Its shallowest skip and bottleneck shapes match a standard `UNetV3` encoder.
- The input divisibility check matches existing behavior.

### 12.2 Initialization test

For every LoRAConv2D:

- `lora_B` is zero.
- `lora_A` is initialized.
- base weight and bias exactly equal the copied pretrained values.
- base weight and bias require no gradients.
- unmerged output equals base output.

### 12.3 Merge equivalence test

For a batch of random float32 inputs:

```text
before = LoRAConv2D.forward(x)
module.merge_weights()
after = module.forward(x)
assert allclose(before, after)
module.unmerge_weights()
assert allclose(before, module.forward(x))
```

Repeat for:

- 1×1 conv
- 3×3 conv
- stride 1
- stride 2
- different padding/dilation
- base conv with and without bias
- float16 CPU/CUDA or only where supported

### 12.4 Encoder equivalence test

Load an ordinary `UNetV3` pretrained checkpoint into a matching `LoRAEncoder`.

- `lora_B` starts zero.
- standard and LoRA-encoder outputs match with `lora_B` zero.
- after a backward pass, only adapters and enabled BN parameters change.
- base weights remain byte-for-byte unchanged.
- merge/unmerge gives the expected encoder output tolerance.

### 12.5 Training-mode test

- Adapter parameters receive gradients.
- Base convolution parameters receive no gradients.
- `merged=False` remains false while optimizing.
- `train()` does not merge automatically.
- checkpoints restore rank, alpha, and factor values.

### 12.6 Test-mode test

- `eval()` followed by `merge_lora()` uses no adapter branches.
- TTA calls use the merged weights.
- merge is idempotent.
- export state dict contains ordinary convolution names and shapes.
- the resulting module runs in standard InstanSeg inference code.

## 13. State-machine semantics

The full model lifecycle is:

```text
[pretrained checkpoint]
        |
        v
[copy base weights; initialize B=0]
        |
        v
[unmerged training state]
  W_eff = W_base + composed DeltaW
        |
        v
[unmerged eval verification]
  compare against deployment merge
        |
        v
[merge once]
  W_base <- W_base + composed DeltaW
        |
        v
[merged test/export state]
  forward = ordinary Conv2d
        |
        v
[optional unmerge]
  W_base <- W_base - composed DeltaW
        |
        v
[resume unmerged training]
```

At no point should merged state be inferred from `model.training` or `requires_grad`. Merge status is explicit.

## 14. Acceptance criteria

The implementation is complete only if:

1. `LoRAConv2D` starts at exact pretrained function for `B=0`.
2. 3×3 and 1×1 LoRA updates compose to the exact base weight shape.
3. Merge and unmerge are inverse operations within numerical precision.
4. `LoRAEncoder` has the exact `unet_v3` encoder topology and skip contract.
5. Only LoRA and explicitly enabled normalizer parameters train.
6. Test/export merges once and removes adapter runtime branches.
7. Standard InstanSeg inference can consume the merged model.
8. Checkpoints distinguish unmerged and merged states.
9. The implementation does not apply adapter branches to pooling, activation, or BatchNorm.

