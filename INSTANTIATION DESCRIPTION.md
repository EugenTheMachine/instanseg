# InstanSeg Instance Clustering / Instantiation Description

## Scope

This document describes, step by step, how the original InstanSeg pipeline turns a dense model prediction into final cell instance labels. It focuses on the clustering/instantiation mechanism: how pixels are assigned to cell instances based on the predicted embeddings, sigma channels, and seed map.

Primary implementation references:

- [instanseg/utils/loss/instanseg_loss.py](instanseg/utils/loss/instanseg_loss.py) — `InstanSeg.postprocessing`, `torch_peak_local_max`, `centre_crop`, `compute_crops`, `feature_engineering`, `ProbabilityNet`, `convert`, `merge_sparse_predictions`, `find_connected_components`
- [instanseg/utils/models/InstanSeg_UNet.py](instanseg/utils/models/InstanSeg_UNet.py) — raw model output production
- [instanseg/utils/pytorch_utils.py](instanseg/utils/pytorch_utils.py) — sparse IoU, remapping, flood fill/hole filling utilities used by postprocessing

## 1. Inputs

### 1.1 Model prediction

The input to instantiation is a model prediction tensor for one image (or batch item handled per image), with shape:

```text
C_out x H x W   (or N x C_out x H x W before per-item handling)
```

Default/original channel layout:

```text
[ coords (dim_coords=2), sigma (n_sigma=2), seed (dim_seeds=1) ]
C_out = dim_out = dim_coords + n_sigma + dim_seeds = 5
```

Channel semantics:

- `coords[0:dim_coords]`: raw spatial embedding logits.
- `sigma[dim_coords:dim_coords+n_sigma]`: raw scale/context channels.
- `seed[-dim_seeds:]`: raw seed/objectness channels.

### 1.2 Postprocessing parameters

`InstanSeg.postprocessing` accepts:

- `mask_threshold` (default 0.53): threshold for seed mask foreground and crop mask acceptance.
- `peak_distance` (default 4): neighborhood radius for local maxima detection.
- `seed_threshold` (default 0.5): minimum seed-map value for candidate seed.
- `overlap_threshold` (default 0.5): IoU threshold for merging overlapping instance proposals.
- `mean_threshold` (default -10000): minimum mean mask-map value inside a proposal.
- `fg_threshold` (default 0.5): foreground threshold when `dim_seeds > 1`.
- `window_size` (default 128): crop half/patch size used for local instance classification.
- `min_size` (default 10): minimum proposal area in pixels.
- `max_seeds` (default from instance/config): cap on candidate seeds.
- `cleanup_fragments` (default False in signature; config may override): remove disconnected crop fragments and fill holes.

## 2. Step-by-Step Instantiation Algorithm

### Step 0: Select prediction channels

The method slices the relevant output channels:

```py
prediction_i = prediction[:dim_out, :, :]
height, width = prediction_i.size(1), prediction_i.size(2)
```

Only the first `dim_out` channels are used for instantiation.

### Step 1: Build the fixed coordinate grid

A deterministic coordinate map `xxyy` is generated:

```py
xxyy = generate_coordinate_map(mode="linear", spatial_dim=self.dim_coords, height=height, width=width, device=device)
```

For 2D, this creates two grids:

- `xx`: 0 to `width*64/256` along x
- `yy`: 0 to `height*64/256` along y

Shape: `dim_coords x H x W`. This provides the absolute coordinate frame for decoded spatial embeddings.

### Step 2: Decode spatial embeddings

Raw coord channels are converted into absolute embedding coordinates:

```py
fields = (torch.sigmoid(prediction_i[0:self.dim_coords]) - 0.5) * 8
fields = fields + xxyy
```

Result: `fields` has shape `dim_coords x H x W`. For each pixel, `fields[:, y, x]` is the predicted instance-location embedding in grid space. Pixels that belong to the same instance should have embeddings close to that instance's seed/centroid embedding.

### Step 3: Read sigma and seed maps

```py
sigma = prediction_i[self.dim_coords:self.dim_coords + self.n_sigma]
```

Seed interpretation depends on `dim_seeds`:

#### Case A: `dim_seeds == 1`

```py
mask_map = ((prediction_i[-1]) / 15) + 0.5
binary_map = mask_map
```

The single seed channel is treated as a distance-like/EDT-like seed map rescaled to confidence.

#### Case B: `dim_seeds > 1`

```py
binary_map = torch.sigmoid(prediction_i[-1])
mask_map = (prediction_i[-2] / 15).clone() + 0.5
mask_map[~(binary_map > fg_threshold)] = 0
```

The last channel gates foreground; the second-to-last is used as seed confidence.

`mask_map` is the seed confidence map used for peak detection. `binary_map` is later passed to merge logic.

### Step 4: Early empty-image exit

If no seed/foreground confidence passes the mask threshold:

```py
if (mask_map > mask_threshold).max() == 0:
    return zeros label map
```

This avoids unnecessary crop computation when there are no object candidates.

### Step 5: Detect candidate seed locations

If no precomputed seeds are supplied, local maxima are found:

```py
local_centroids_idx = torch_peak_local_max(
    mask_map, neighbourhood_size=int(peak_distance), minimum_value=seed_threshold
)
```

#### `torch_peak_local_max` algorithm

Input: 2D image `mask_map`.

1. Reshape to `1x1xHxW`.
2. Run max pooling with `kernel_size = 2*neighbourhood_size + 1`, stride 1, same padding, returning max indices.
3. Build an index tensor containing each element's flattened index.
4. Mark a pixel as a peak when:
   - the pooled max index at that location is the pixel's own index, and
   - pooled value is `> minimum_value`.
5. Return `torch.nonzero(peak_local_max.squeeze())` as `K x 2` integer `(row, col)` coordinates.

This yields one candidate seed per local maximum neighborhood, subject to the threshold.

### Step 6: Cap candidate seeds

If there are too many seeds:

```py
if max_seeds is not None and local_centroids_idx.shape[0] > max_seeds:
    seed_scores = mask_map.squeeze()[local_centroids_idx[:, 0], local_centroids_idx[:, 1]]
    top_indices = torch.topk(seed_scores, k=max_seeds).indices
    local_centroids_idx = local_centroids_idx[top_indices]
```

The candidates are ranked by seed confidence in `mask_map`, keeping only the strongest `max_seeds`. This controls memory/runtime in dense images.

### Step 7: Gather centroid embeddings

For each selected seed pixel `(r,c)`, sample the decoded spatial embedding:

```py
fields_at_centroids = fields[:, local_centroids_idx[:, 0], local_centroids_idx[:, 1]]
```

Shape: `dim_coords x K`. Transposed to `K x dim_coords` when passed as `centres`/`c`.

This gives one reference embedding vector per candidate instance. The instance question becomes: "which pixels around this seed have spatial embedding/sigma features consistent with belonging to this seed?"

### Step 8: Compute local instance crops

`compute_crops` is called:

```py
crops, coords = compute_crops(
    fields,
    fields_at_centroids.T,
    sigma,
    local_centroids_idx.int(),
    feature_engineering=self.feature_engineering,
    pixel_classifier=self.pixel_classifier,
    mask_threshold=mask_threshold,
    cleanup_fragments=cleanup_fragments,
    window_size=window_size,
)
```

#### 8.1 Crop window placement (`centre_crop`)

For each centroid, `centre_crop` creates a `window_size x window_size` window centered on the centroid, clamped so the window stays inside image bounds.

- Centroid rows/cols are clamped to `[window_size//2, h-window_size//2]` and `[window_size//2, w-window_size//2]`.
- A meshgrid of local window coordinates is created and offset by the top-left of each window.
- Output `mesh_grid_flat` has shape `(2, K*window_size*window_size)` and contains absolute `(row, col)` pixel coordinates for all crop pixels.
- `window_slices` stores window bounds.

#### 8.2 Feature engineering

`feature_engineering` builds per-crop, per-pixel classifier features.

Input:

- `x`: decoded spatial embeddings, `E x H x W`, where `E=dim_coords`.
- `c`: centroid embeddings, `K x E`.
- `sigma`: `S x H x W`, where `S=n_sigma`.
- `mesh_grid_flat`: flattened crop pixel coordinates.

Processing:

1. Concatenate spatial embedding and sigma: `cat([x, sigma])`, shape `(E+S, H, W)`.
2. Gather crop pixels using `mesh_grid_flat`.
3. Rearrange to `K x (E+S) x window x window`.
4. Subtract centroid spatial embedding from spatial channels only:

```py
x[:, :E] -= c_shaped
```

5. Flatten to `(K*window*window, E+S)`.

The resulting feature per pixel is:

```text
[ emb_x(p)-emb_x(c), emb_y(p)-emb_y(c), sigma_1(p), sigma_2(p), ... ]
```

This is the local instance-affinity representation: pixels whose decoded embedding is close to the selected centroid embedding get small relative spatial offsets.

#### 8.3 Pixel classifier (`ProbabilityNet`)

`ProbabilityNet` is a small MLP:

```text
Linear(E+S, W) -> ReLU -> Linear(W, W) -> ReLU -> Linear(W, 1)
```

It is applied to flattened crop features and reshaped to:

```text
K x 1 x window_size x window_size
```

Each value is a logit for "this pixel belongs to candidate instance K".

#### 8.4 Optional fragment cleanup

If `cleanup_fragments` is enabled and `mask_threshold` is provided:

1. Build seed masks at centroid locations inside each crop.
2. Flood-fill from those seeds over pixels where `sigmoid(crop) >= mask_threshold`.
3. Fill holes inside flooded regions.
4. Zero logits outside filled region; set hole pixels to `mask_threshold`.

This suppresses disconnected fragments not connected to the seed and fills interior holes.

#### 8.5 Crop coordinate packaging

`compute_crops` returns:

- `x`: crop logits, `K x 1 x window_size x window_size`
- `iidd`: coordinate tensor with rows `[instance_crop_id, row, col]` flattened over all crop pixels.

The instance crop id is 0-based in `iidd`; downstream merge converts as needed.

## 9. Convert Crop Probabilities to Sparse Candidate Labels

After crops are computed, postprocessing discards the crop id row:

```py
coords = coords[1:]  # keep spatial coordinates
```

`merge_sparse_predictions` receives sigmoid probabilities `crops`, coords, `binary_map/mask_map`, output size, and thresholds.

### 9.1 Initial per-pixel winner selection (`convert`)

`convert(x, coords, size=(H,W), mask_threshold)` builds an initial label image:

1. Flatten crop probabilities and corresponding crop labels/coords.
2. Keep only pixels with probability >= `mask_threshold`.
3. Build array rows `[linear_index, y, x, label, prob-or-label helper]`.
4. Sort by descending probability (stable).
5. Sort by linear pixel index (stable).
6. For each pixel index, keep first occurrence — because of previous sort, this is the highest-probability candidate label for that pixel.
7. Write selected labels into an output image of shape `H x W`.

This gives a greedy initial assignment where each pixel can belong to at most one winning proposal.

## 10. Build Sparse Proposal Masks

`merge_sparse_predictions` also builds a sparse one-hot representation over all crop pixels above threshold:

- `sparse_onehot` has shape `(K, H*W)`, where entry is true if proposal K claims that flattened pixel above `mask_threshold`.
- `object_areas` are sparse sums per proposal.
- `mean_mask_value = sum(mask_map[pixel] * proposal_pixel) / object_areas`.

Proposals are marked for removal if:

```py
~(mean_mask_value > mean_threshold and object_areas > min_size)
```

So a proposal must be both sufficiently large and sufficiently supported by the seed/mask map.

## 11. Resolve Overlaps and Merge Connected Proposals

### 11.1 Proposal overlap graph

The code computes pairwise IoU between sparse proposal masks:

```py
iou = fast_sparse_iou(sparse_onehot)
```

It then builds an adjacency/merge criterion:

```py
remapping = find_connected_components((iou > overlap_threshold).float())
```

### 11.2 Connected components (`find_connected_components`)

This is a TorchScript-compatible label propagation over the adjacency matrix:

1. Validate binary symmetric adjacency.
2. Initialize each node label to its own 1-based index.
3. Add self-loops.
4. Iteratively propagate minimum labels across neighbors using `scatter_reduce_` with `amin`.
5. Stop when labels converge, or after max iterations.
6. Return remapping tensor mapping original ids to component labels.

Effect: proposals connected by IoU above `overlap_threshold` (directly or transitively) are merged into one component/instance id.

### 11.3 Apply remapping and removal

- `labels = remap_values(remapping, labels)` rewrites the initial winner-take-all label map to merged component labels.
- Proposals failing area/mean-mask criteria are removed from the final label map by setting their ids to 0.

The result is a 2D integer instance label map (`H x W`), returned as `1 x H x W` by postprocessing.

## 12. Final Output

`InstanSeg.postprocessing` returns:

```text
1 x H x W integer tensor
```

- `0` = background / no instance.
- positive integers = instance ids after merge/remap/filter.

In training/evaluation orchestration (`instanseg_model.py`), this output is compared against GT instance masks for metrics such as precision/recall/F1/Dice.

## 13. Training-Time Relation (Same Mechanism, Different Seed Source)

During loss computation (`InstanSeg.forward`), instantiation-like crop classification is also used:

- Seeds/centroids are selected from `sigmoid(seed_map[0]) * onehot_labels.sum(0)` restricted to GT objects.
- `centres` are sampled from predicted spatial embeddings at these centroids.
- `compute_crops` generates crop logits using the same feature engineering and `ProbabilityNet`.
- Loss compares crop logits to GT one-hot instance crops.

The main difference is that training uses GT-guided/seed-map-guided centroids and computes losses, while inference uses predicted seed peaks and merges crop masks into a final label image.

## 14. Instance Differentiation Rules (Summary)

A pixel ends up in an instance through these rules:

1. **Seed eligibility**: a local peak in `mask_map` above `seed_threshold` creates/keeps a candidate.
2. **Embedding affinity**: pixel classifier receives relative spatial embedding `E(p)-E(seed)` plus sigma; high sigmoid score means pixel matches that seed.
3. **Crop threshold**: pixels below `mask_threshold` in a crop are not considered proposal members.
4. **Greedy pixel winner**: in `convert`, if multiple proposals claim a pixel, highest probability wins initial assignment.
5. **Proposal quality filter**: proposals with mean mask support <= `mean_threshold` or area <= `min_size` are removed.
6. **Overlap merge**: proposals with IoU > `overlap_threshold` are connected and merged by graph components.
7. **Background**: pixels not assigned to any surviving proposal remain 0.

This combination makes InstanSeg an embedding-based instance segmentation method: embeddings provide the coordinate/affinity space, seeds provide object proposals, and local crop classification plus merge/filter rules produce final instance IDs.
