# InstanSeg Embeddings (Original)

## Scope

This document describes the original InstanSeg embedding/output representation used by the InstanSeg U-Net pipeline: the center-directed spatial embedding channels, the sigma channels, and the seed channels. It is grounded in the current implementation in:

- [instanseg/utils/models/InstanSeg_UNet.py](instanseg/utils/models/InstanSeg_UNet.py)
- [instanseg/utils/model_loader.py](instanseg/utils/model_loader.py)
- [instanseg/utils/loss/instanseg_loss.py](instanseg/utils/loss/instanseg_loss.py)
- [instanseg/instanseg_model.py](instanseg/instanseg_model.py)
- [instanseg/scripts/train.py](instanseg/scripts/train.py)
- [instanseg/scripts/test.py](instanseg/scripts/test.py)
- [instanseg/utils/utils.py](instanseg/utils/utils.py)

## 1. High-Level Purpose

InstanSeg predicts a dense per-pixel output tensor. The output is not a direct instance label map. Instead, it contains embedding/auxiliary channels that are decoded into instance masks by a seed-and-crop postprocessing procedure.

The original embedding design has three roles:

1. **Spatial embedding (`dim_coords`)**: for each pixel, predict where that pixel belongs in instance space. After decoding, this becomes an absolute coordinate prediction used to group pixels with an instance seed/centroid.
2. **Sigma (`n_sigma`)**: per-pixel scale/context channels passed to the pixel classifier alongside spatial embedding features.
3. **Seed map (`dim_seeds`)**: per-pixel seedness/objectness signal used to detect candidate instance centers.

## 2. Raw Model Output Contract

### 2.1 Channel counts

The default/original configuration is:

- `dim_coords = 2`
- `n_sigma = 2`
- `dim_seeds = 1`
- `dim_out = dim_coords + n_sigma + dim_seeds = 5`

These values are configured through model dictionaries/config/CLI and consumed by `InstanSeg` loss/postprocessing.

### 2.2 Channel order

The raw prediction tensor has shape:

```text
N x C_out x H x W
```

with channel order:

```text
[ coords (dim_coords), sigma (n_sigma), seeds (dim_seeds) ]
```

Equivalent slicing used by `InstanSeg`:

```py
spatial_raw = prediction_b[:, 0:self.dim_coords]
sigma       = prediction_b[:, self.dim_coords:self.dim_coords + self.n_sigma]
seed_map    = prediction_b[:, -self.dim_seeds:]
```

For the default 5-channel case:

| Channel index | Name | Default count | Role |
|---:|---|---:|---|
| 0 | coord x | 1 | Raw spatial embedding component, x direction |
| 1 | coord y | 1 | Raw spatial embedding component, y direction |
| 2 | sigma 1 | 1 | Scale/context feature for pixel classifier |
| 3 | sigma 2 | 1 | Scale/context feature for pixel classifier |
| 4 | seed | 1 | Seed/objectness map for instance detection |

### 2.3 Where the output is produced

In [instanseg/utils/models/InstanSeg_UNet.py](instanseg/utils/models/InstanSeg_UNet.py):

- `UNet` is a factory base class. For `model_type="instanseg_unet"` it instantiates `InstanSeg_UNet`.
- `InstanSeg_UNet.__init__` builds an encoder and one or more decoders. `out_channels` is normalized so it is a list of head groups.
- `Decoder.__init__` creates final `1x1` projection blocks, one per output value in the head group:

```py
self.final_block = nn.ModuleList([
    conv_norm_act(layers[-1], out_channel, 1, norm=..., act=None)
    for out_channel in out_channels
])
```

- `Decoder.forward` runs decoder blocks over skips and concatenates final head outputs:

```py
x = torch.cat([final_block(x) for final_block in self.final_block], dim=1)
```

- `InstanSeg_UNet.forward` validates input, runs encoder, collects skips, runs decoders, and concatenates decoder outputs:

```py
return torch.cat([decoder(x, skips) for decoder in self.decoders], dim=1)
```

The UNet produces raw logits/features. It does not apply the coordinate transform, seed peak detection, or instance grouping; those are applied by `InstanSeg` loss/postprocessing.

### 2.4 How `out_channels` is assembled

In [instanseg/utils/model_loader.py](instanseg/utils/model_loader.py), `build_model_from_dict` constructs the UNet output layout:

```py
n_seeds = build_model_dictionary["dim_seeds"]
if not multihead:
    out_channels = [[build_model_dictionary["dim_coords"], build_model_dictionary["n_sigma"], n_seeds]]
else:
    out_channels = [[build_model_dictionary["dim_coords"]], [build_model_dictionary["n_sigma"]], [n_seeds]]
```

This means:

- **Single-head**: one decoder produces all channels and splits them by final 1x1 heads.
- **Multihead**: separate decoders/heads produce coords, sigma, and seeds, then are concatenated in that order.

## 3. Coordinate Grid (`xxyy`)

Defined in [instanseg/utils/loss/instanseg_loss.py](instanseg/utils/loss/instanseg_loss.py) as `generate_coordinate_map`.

For the linear 2D case:

```py
xx = torch.linspace(0, width * 64 / 256, width, device=device).view(1, 1, -1).expand(1, height, width)
yy = torch.linspace(0, height * 64 / 256, height, device=device).view(1, -1, 1).expand(1, height, width)
xxyy = torch.cat((xx, yy), 0)
```

Properties:

- Shape: `dim_coords x H x W` (normally `2 x H x W`).
- Dtype/device follow the created tensor/device.
- Values are absolute coordinates in a fixed scaled image space.
- Scale is `64/256 = 0.25` grid units per pixel. For a 256-pixel dimension, coordinates span `0..64`.
- It is deterministic and independent of image content; the network predicts offsets relative to this grid.

## 4. Spatial Embedding (Center-Directed)

### 4.1 Raw to decoded embedding

The first `dim_coords` channels are decoded as:

```py
spatial_emb = (torch.sigmoid(prediction_b[:, 0:self.dim_coords]) - 0.5) * 8 + xxyy
```

This is used in both training (`InstanSeg.forward`) and postprocessing (`InstanSeg.postprocessing`, and mirrored in `InstanSeg_Torchscript`).

### 4.2 Mathematical/semantic interpretation

For each pixel `p` at grid location `g(p)=xxyy[:,y,x]`, the model outputs raw coord logits `r(p)`. The decoded spatial embedding is:

```text
E(p) = (sigmoid(r(p)) - 0.5) * 8 + g(p)
```

Interpretation:

- `sigmoid(r(p))` is in `(0,1)`.
- `(sigmoid(r(p)) - 0.5) * 8` is in approximately `(-4, 4)` grid units.
- Adding `g(p)` makes `E(p)` an absolute coordinate in the same coordinate system as `xxyy`.
- `E(p)` is trained to be an instance-center/location embedding: pixels belonging to the same instance should map to compatible embedding locations so that seed-centroid-based grouping can recover the instance.

The embedding is "center-directed" in effect because postprocessing selects seed/centroid locations and compares a pixel's embedding to the embedding sampled at the centroid. The relative feature `E(p) - E(c)` is near zero for pixels whose embedding agrees with centroid `c`.

### 4.3 Role in training

In `InstanSeg.forward`:

1. Compute `spatial_emb_batch` for the batch.
2. For each image, obtain GT instance map and optionally a mask for sparse labels (`instance < 0` ignored).
3. Compute seed loss.
4. If there are object instances, convert to one-hot labels.
5. Find training centroids from seed map and GT object presence:

```py
seed_map_tmp = torch.sigmoid(seed_map[0])
centroids = torch_peak_local_max(seed_map_tmp.squeeze() * onehot_labels.sum(0), neighbourhood_size=3, minimum_value=0.5).T
centres = spatial_emb[:,centroids[0],centroids[1]].detach().T
```

6. Limit objects/seeds by `num_instance_cap`/random permutation for memory.
7. For selected centroids, get crop predictions via `compute_crops`.
8. Compute instance binary loss between predicted crops and GT one-hot crops.

Important details:

- The centroid embedding is detached (`.detach()`), so the crop classifier loss does not backpropagate through centroid sampling in that specific tensor path.
- Centroids are selected where the seed prediction is strong and inside GT objects.
- The spatial embedding is used as the field over which local instance crops are classified.

### 4.4 Role in postprocessing

In `InstanSeg.postprocessing`:

1. Decode `fields = (sigmoid(pred[0:dim_coords]) - 0.5) * 8` and add `xxyy`.
2. Detect seed centroids from the seed mask map.
3. Sample embeddings at detected centroids:

```py
fields_at_centroids = fields[:, local_centroids_idx[:, 0], local_centroids_idx[:, 1]]
```

4. Pass `fields` and centroid embeddings to `compute_crops`.
5. Merge predicted instance crops into a label image.

The spatial embedding therefore supplies the per-pixel location field and the per-instance reference vector.

## 5. Sigma Channels

### 5.1 Definition

Sigma channels are raw prediction channels:

```py
sigma = prediction_b[:, self.dim_coords:self.dim_coords + self.n_sigma]
```

Default: `n_sigma=2`.

### 5.2 Role

Sigma is not converted by the spatial coordinate formula. It is passed as additional per-pixel input to feature engineering and then to `ProbabilityNet`.

In feature engineering, sigma is concatenated with spatial embedding before cropping:

```py
x = torch.cat([x, sigma])[:, mesh_grid_flat[0], mesh_grid_flat[1]]
...
x = rearrange(x, '(E) (C H W) -> C (E) H W', E=E+S, ...)
x[:, :E] -= c_shaped
```

Only the first `E=dim_coords` channels are center-relative; sigma channels remain as-is in the feature vector. This gives the pixel classifier local scale/uncertainty/context information learned by the model.

## 6. Seed Channels

### 6.1 Definition

Seed channels are the last `dim_seeds` channels:

```py
seed_map = prediction_b[:, -self.dim_seeds:]
```

Default: `dim_seeds=1`.

### 6.2 Seed loss

Configured by `InstanSeg.update_seed_loss` in [instanseg_loss.py](instanseg/utils/loss/instanseg_loss.py).

Supported modes:

- `binary_xloss`: BCEWithLogitsLoss on `(y>0).float()`, optional mask for sparse labels.
- `l1_distance` / `l2_distance`: compare seed map to transformed instance-wise EDT target: `(instance_wise_edt(y.float(), edt_type='edt') - 0.5) * 15`. Optional background weighting and mask.
- `distance_and_binary_loss`: expects two seed channels; first channel uses distance loss on EDT target where `y>0`, second uses binary loss for foreground.

### 6.3 Seed map interpretation in postprocessing

For `dim_seeds == 1`:

```py
mask_map = ((prediction_i[-1]) / 15) + 0.5
binary_map = mask_map
```

The raw seed channel is rescaled from the EDT-like training range back to a 0..1-like confidence map. `torch_peak_local_max` is run on `mask_map`.

For `dim_seeds > 1`:

```py
binary_map = torch.sigmoid(prediction_i[-1])
mask_map = (prediction_i[-2] / 15).clone() + 0.5
mask_map[~(binary_map > fg_threshold)] = 0
```

The second-to-last channel is treated as seed confidence; the last as binary foreground mask.

### 6.4 Seed role

The seed map answers: "where should instance proposals/centroids be placed?" It does not define the full instance mask by itself. It provides candidate seeds that are converted into centroid embeddings and then into instance masks through crop classification.

## 7. Feature Engineering and ProbabilityNet

### 7.1 Purpose

The spatial embedding gives a global-ish per-pixel coordinate prediction; instance segmentation requires deciding which pixels belong to a specific seed/centroid. `compute_crops` + `feature_engineering` + `ProbabilityNet` perform this local instance membership classification.

### 7.2 `compute_crops`

Defined in [instanseg_loss.py](instanseg/utils/loss/instanseg_loss.py). Inputs include:

- `x`: decoded spatial embedding field (`dim_coords,H,W`)
- `c`: centroid embeddings (`C,dim_coords`)
- `sigma`: sigma channels (`n_sigma,H,W`)
- `centroids_idx`: integer centroid pixel locations
- `feature_engineering`, `pixel_classifier`
- `window_size`, optional `mask_threshold`, `cleanup_fragments`

It builds square crops around centroids, computes engineered features, runs `pixel_classifier`, reshapes to `C,1,window_size,window_size`, and optionally removes fragments/fills holes by flood fill when cleanup is enabled.

### 7.3 `feature_engineering`

For `feature_engineering_function` in `"0"` or `"7"`:

```py
x = torch.cat([x,sigma])[:, mesh_grid_flat[0], mesh_grid_flat[1]]
x = rearrange(x, '(E) (C H W) -> C (E) H W', E=E+S, C=C, H=2*window_size, W=2*window_size)
x[:,:E] -= c_shaped
x = rearrange(x, 'C (E) H W -> (C H W) (E)', E=E+S)
return x
```

Where:

- `E = dim_coords` spatial embedding channels.
- `S = n_sigma` sigma channels.
- `c_shaped` is the selected centroid embedding, shape `C,E,1,1`.
- Output shape is `(C*Hcrop*Wcrop, E+S)`.

The subtraction `x[:,:E] -= c_shaped` makes the first `dim_coords` features relative to the candidate instance center. This is the core center-directed grouping signal consumed by the classifier.

### 7.4 `ProbabilityNet`

`ProbabilityNet` is a small MLP:

```py
Linear(embedding_dim, width) -> ReLU
Linear(width, width) -> ReLU
Linear(width, 1)
```

It receives flattened per-pixel engineered features and outputs one logit per crop pixel. `InstanSeg.initialize_pixel_classifier` sets:

```py
MLP_input_dim = self.feature_engineering_width + self.n_sigma - 2 + self.dim_coords
```

For defaults, this is 4. The model stores the classifier as `model.pixel_classifier` so it can be reused by postprocessing/TorchScript export.

## 8. Postprocessing: From Embeddings to Instance Labels

The main postprocessing path is `InstanSeg.postprocessing` in [instanseg_loss.py](instanseg/utils/loss/instanseg_loss.py).

### 8.1 Steps

1. **Prepare prediction**: accept tensor/ndarray; move to device.
2. **Slice channels**: `prediction_i = prediction[:dim_out, :, :]`.
3. **Decode spatial embedding**: add sigmoid-scaled coord channels to `xxyy`.
4. **Read sigma and seed maps**.
5. **Early exit**: if no seed map value above `mask_threshold`, return zeros.
6. **Detect seeds**: `torch_peak_local_max(mask_map, neighbourhood_size=peak_distance, minimum_value=seed_threshold)`.
7. **Cap seeds**: if more than `max_seeds`, keep top scores from `mask_map`.
8. **Sample centroid embeddings** at seed locations.
9. **Compute instance crops**: `compute_crops(fields, fields_at_centroids.T, sigma, ...)`.
10. **Merge crops**: `merge_sparse_predictions(...)` combines crop masks into a single label map, resolving overlaps/conflicts and applying thresholds/sizes.
11. **Return**: `labels[0][None]` as `1,H,W`.

### 8.2 Key parameters

- `mask_threshold`: foreground/seed mask threshold.
- `peak_distance`: local-max neighborhood for seed detection.
- `seed_threshold`: minimum seed map value for peak selection.
- `overlap_threshold`, `mean_threshold`, `min_size`: merge/cleanup controls.
- `window_size`: crop size around seed.
- `max_seeds`: cap on candidate seeds.
- `cleanup_fragments`: remove disconnected fragments in crop.

## 9. TorchScript/Export Path

`InstanSeg_Torchscript` in [instanseg_loss.py](instanseg/utils/loss/instanseg_loss.py) wraps a traced model and reproduces postprocessing. It carries `dim_coords`, `n_sigma`, `dim_seeds`, `pixel_size`, `feature_engineering_function`, and default postprocessing params. It slices channels the same way, builds `xxyy`, decodes spatial embeddings, detects seed peaks, gathers centroid embeddings, computes crop features, applies `pixel_classifier`, and merges/returns instance labels.

This path is important because exported models must preserve the same embedding semantics as training/postprocessing code.

## 10. Configuration and Plumbing

- [instanseg/utils/model_loader.py](instanseg/utils/model_loader.py): reads `dim_in`, `n_sigma`, `dim_out`, `dim_coords`, `dim_seeds`; builds model and `InstanSeg` loss; initializes/loads `pixel_classifier`.
- [instanseg/scripts/train.py](instanseg/scripts/train.py): CLI args include `-n_sigma`, `-dim_coords`, `-dim_seeds`; passes them to `InstanSeg`.
- [instanseg/scripts/test.py](instanseg/scripts/test.py) and [instanseg/utils/utils.py](instanseg/utils/utils.py): load model dict values and construct `InstanSeg`/`InstanSeg_Torchscript`.
- [instanseg/instanseg_model.py](instanseg/instanseg_model.py): includes `dim_seeds`, `dim_coords`, `n_sigma` in flat config defaults and passes them when constructing `InstanSeg`; validation diagnostics read the final seed channel as `out[i, -1]`.

## 11. Summary of Component Roles

| Component | Produced by | Decoded by | Used for |
|---|---|---|---|
| Coord channels (`dim_coords`) | UNet final head(s) | `sigmoid`, scale `*8`, shift `-0.5`, add `xxyy` | Per-pixel center-directed spatial embedding; centroid sampling; relative feature `E(p)-E(c)` |
| Sigma channels (`n_sigma`) | UNet final head(s) | Raw pass-through | Scale/context features in crop classifier |
| Seed channels (`dim_seeds`) | UNet final head(s) | Raw for seed loss; `/15+0.5` and optional sigmoid for postprocess | Seed candidate detection and foreground gating |
| `xxyy` grid | `generate_coordinate_map` | n/a | Absolute coordinate frame for spatial embeddings |
| `ProbabilityNet` | initialized/attached to model | n/a | Classifies crop pixels as belonging to selected seed/centroid |

The original InstanSeg embedding is therefore a structured output: spatial coordinates locate pixels in instance embedding space, sigma provides local scale/context, and seeds provide instance proposals. Postprocessing turns this dense representation into final instance masks.
