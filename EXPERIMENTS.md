# Category-guided fusion experiments

> The current training-only vegetation head and its `vegetation_weight=0.02`
> are documented in [VEGETATION_AUX.md](VEGETATION_AUX.md). Set
> `use_vegetation_aux=False` and `vegetation_weight=0.0` when reproducing the
> earlier geometry-only or category-guidance experiments below.

> Current extension: the five-channel DSM residual branch is documented in
> [DSM_GEOMETRY.md](DSM_GEOMETRY.md). The current utils.py uses the R2 settings
> (legacy Sobel input off, N2 gate off, category/pan weights 0.1/0.05) plus the
> new `use_dsm_geometry_branch=True`. The configuration and local verification
> below describe the earlier category-guidance experiments, not these defaults.

This is an adaptation of the category supervision/confidence ideas in
CSFAFormer to the existing SAM + LoRA, SE fusion, BAM, PAN and CIAPNet head.
It is not a full reproduction of CSFAFormer or its CSTM attention module.

## Configuration and training

Edit `utils.py`. The default is `MODE = 'Train'` with all four options enabled:

```python
MODEL_OPTIONS = dict(
    use_category_supervision=True,
    use_confidence_fusion=True,
    use_category_pan=True,
    use_dsm_geometry=True,
)
LOSS_OPTIONS = dict(category_weight=0.4, pan_weight=0.2,
                    decoder_weight=0.0, ignore_index=6)
```

Confirm the dataset paths in `utils.py` and the pretrained encoder file
`weights/sam_vit_l_0b3195.pth`, then run in your training environment:

```bash
python train.py
```

Training prints the experiment flags and each unweighted loss component.
The existing optimizer, learning rate, splits, crop size and epoch budget are
retained. The first scheduled validation can now save a checkpoint even if
mIoU is below the previous hard-coded threshold of 0.83.

## Implemented computation

1. DSM is normalized per full tile before cropping in both training and testing.
   Constant tiles become zero; nonfinite values are replaced by the finite
   minimum. All-invalid tiles become zero.
2. The model constructs `[DSM, Sobel_x(DSM), Sobel_y(DSM)]` after augmentation.
   Sobel uses replicate padding and fixed kernels divided by 8. Gradients stay
   signed, approximately in [-0.5, 0.5] for a [0, 1] DSM. There is no per-patch
   gradient normalization that could amplify flat-region noise. Disabling the
   option restores the repeated three-channel DSM input.
3. Separate optical/DSM category heads predict six-class logits at all four
   pyramid scales. Their logits are supervised with ground truth only during
   training. Inference needs only the two input images.
4. Confidence is `(1 - normalized_entropy) * (top1 - top2)`. For each class,
   each modality's support is `confidence * class_probability`. Normalized
   support gives the optical modality share, with an equal-share fallback.
5. At the first three scales, learned channel-to-class associations convert
   class-wise shares into channel/spatial fusion weights. The result is added
   residually to the existing SE sum, with a bounded learned strength initially
   equal to sigmoid(-2), about 0.119. The fourth scale retains plain SE fusion.
6. Calibrated category distributions propagate from coarse to fine through
   learned mixing weights. They gate N2 and the bottom-up transfers into
   N3/N4/N5, with confidence-scaled residual modulation. Local PAN additions,
   BAM and the original decoder remain in the feature path. Separate PAN heads
   supervise the four resulting feature maps.

Confidence and modality probabilities are detached before routing. This keeps
the routing objective from encouraging artificial certainty; the explicit
category losses train the prediction heads and LoRA/FPN. The PAN mixing weights,
PAN gates and channel-to-class associations receive segmentation gradients.

## Loss and ablations

Each auxiliary family is averaged across its four scales:

```text
L = CE(main)
  + 0.4 * (mean CE(optical_heads) + mean CE(DSM_heads))
  + 0.2 * mean CE(PAN_heads)
  + 0.0 * CE(existing_decoder_aux)
```

Logits are bilinearly resized to the target size before CE. Label 6 is ignored;
clutter remains class 5. An all-ignored crop produces a finite zero loss.
The original decoder auxiliary loss is opt-in so it does not confound the
requested experiments. Fusion or category PAN requires category supervision
and a positive category loss weight in the training script.

| Experiment | Supervision | Confidence fusion | Category PAN | DSM geometry |
| --- | --- | --- | --- | --- |
| Original architecture | False | False | False | False |
| Auxiliary supervision only | True | False | False | False |
| Add confidence fusion | True | True | False | False |
| Add category PAN | True | True | True | False |
| Complete model | True | True | True | True |
| Geometry alone | False | False | False | True |

Keep `decoder_weight=0` across the primary comparisons. To isolate PAN routing
from its extra supervision, also compare category PAN with `pan_weight=0`.
Use the same seeds and training budget; compare per-class IoU/F1 and boundaries
in addition to aggregate mIoU. These changes do not establish an accuracy gain.

## Checkpoints and inference

New `.pth` checkpoints contain `model_state_dict`, architecture/loss options,
class count, epoch, score, seed, dataset split and crop size. Their names include
the four architecture flags. They are saved under `resultsv` or `resultsp`.

Set `MODE = 'Test'`, set `CHECKPOINT_PATH` to the trained `.pth`, and keep
`MODEL_OPTIONS` identical to its saved options. Run `python train.py`.
Loading is strict to avoid silently testing randomly initialized new modules.
Legacy plain state dictionaries are accepted only with all options disabled.
Other scripts that load a new checkpoint must extract `model_state_dict` and
instantiate `UNetFormer` with its saved `model_options`.

### Test segmentation images

Set `MODE = 'Test'`, `DATASET`, `CHECKPOINT_PATH` and the checkpoint's
`MODEL_OPTIONS` in `utils.py`, then run `python train.py`. Final sliding-window
inference uses `STRIDE` (default 32); training validation still uses `Stride_Size`.

Each completed test tile produces three full-resolution RGB PNGs:

- `prediction_tile_<id>.png`: the model prediction, using the ISPRS palette.
- `ground_truth_tile_<id>.png`: the original ground-truth label image from
  `LABEL_FOLDER`, with boundaries intact. This is a label reference, not a
  prediction from a separate baseline model.
- `ground_truth_eroded_tile_<id>.png`: the label image from `ERODED_FOLDER`
  actually used for metrics; ignored pixels (class 6) are black.

With `TEST_OUTPUT_DIR = ''`, the default location is
`./resultsv/test_outputs/<checkpoint_name>/stride_32/` for Vaihingen and
`./resultsp/test_outputs/<checkpoint_name>/stride_32/` for Potsdam. The stride
suffix follows `STRIDE`. Directories are created automatically; checkpoint
names exclude the file extension. Different checkpoint names are kept apart;
rerunning the same checkpoint/stride overwrites its images. Set
`TEST_OUTPUT_DIR` to a custom directory if needed.

Images are saved as each tile finishes, without resizing, masking predictions,
or changing the metric inputs. Training-time validation does not export images.
Synchronize `train.py`, `utils.py`, and `segmentation_visualization.py` to the server.

### Numbered four-column comparison figures

`TEST_COMPARISON_OPTIONS` in `utils.py` enables comparison export during
`MODE = 'Test'` by default. Columns are **DSM | TOP | Ground Truth | CGGE-Net
(Ours)**, with visible patch identifiers and the ISPRS class-color legend.

```python
TEST_COMPARISON_OPTIONS = dict(
    enabled=True,
    patch_size=256,
    rows_per_figure=5,          # Use 1 for one crop per comparison figure.
    save_individual_patches=True,
)
```

Output is under `<test_output_dir>/vis_256/<DATASET>_test/`. Each tile produces:

- `comparison_5_p001-p005.png`, etc.: five aligned rows per page by default;
  the final page can contain fewer rows.
- `5_x0000_y0256_p002_dsm.png`, `_rgb.png`, `_gt.png`, `_pred.png`: corresponding
  individual crops when enabled. `_rgb` denotes TOP, preserving the old suffix.
- `index_tile_5.csv`: all patch IDs, row/column coordinates, sizes, comparison
  filenames and row positions, so selected regions can be matched across models.

Numbering follows `decoder_FPN:train2.py`:
`{tile_id}_x{x:04d}_y{y:04d}_p{patch_idx:03d}`. `x` is the **row** and `y` the
**column**, in original-image pixels. `p001` restarts for every tile; scanning
is row-major with step equal to `patch_size`. Last windows shift back to fit
the image, preserving the original edge-window order and overlap. An image
must be at least `patch_size` in both dimensions. Potsdam tile IDs such as
`4_10` are preserved verbatim. The checked `mamba_opt002` branch uses tile IDs
in whole-image output names but does not contain the fine-grained crop exporter;
the detailed rule above comes from `decoder_FPN`.

TOP retains the model's input channels: Vaihingen **IRRG** (false color),
Potsdam **RGB**. DSM uses the same whole-tile normalization as inference,
not per-crop contrast stretching. GT uses original labels with intact
boundaries; class 6 is black. All four panels use the same coordinates and
are pasted without resizing. Titles and IDs sit outside image pixels.

Predictions are cropped from the final, overlapping-window fused result used
for test metrics; no second model forward or heatmap computation is performed.
The old `decoder_FPN` VIS exporter instead inferred individual patches, so
matching crop numbers align the regions but do not by themselves establish
identical inference settings. To compare models, use the same inference
stride, input preprocessing and crop settings. Crop numbering is independent
of inference `STRIDE`. All crops are exported in order, without filtering for
good predictions. When changing layout settings, the current CSV lists the
current pages; choose a new `TEST_OUTPUT_DIR` if you want a separate export.

Synchronize **`train.py`, `utils.py`, and `segmentation_visualization.py`** to
the server. Setting `enabled=False` keeps the three whole-tile PNG outputs
but disables numbered comparisons. Training validation exports neither.

Focused checks: `python -m unittest discover -s tests -p test_segmentation_visualization.py -v`.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover geometry, normalization, confidence fallbacks, supervised gradients,
PAN propagation, ablation combinations, save/load equivalence and CUDA AMP
when available. Integration tests use the real SAM/LoRA encoder implementation
at reduced width/depth without pretrained weights, and the production decoder.
They do not replace full-resolution pretrained training or held-out evaluation.

Local verification: all 13 tests passed, including a CUDA forward/backward pass
at the configured 256x256 crop and window size 8. An additional comparison with
the pre-change Git version confirmed strict state compatibility and bit-exact
evaluation outputs when all four options are disabled (shared test weights).
The configured pretrained checkpoint and Vaihingen dataset directory were not
present locally, so no dataset accuracy measurement was performed.
