# Reproducing the ChickenAct benchmark

You can verify [the scores in Figures 2–4](../README.md#results-and-discussion) from the saved predictions with Python alone. Repeating the experiment from the videos also requires the original dataset, pretrained weights and a GPU. Run all commands from the repository root.

## 1. Check the published scores

Use Python 3.12. No packages or downloads are needed for this step.

```sh
python reproducibility/check_results.py
```

The [checker](check_results.py) rebuilds the 12 training orders, checks that the test site is absent from each training set, and reads one prediction per model, clip, label count and draw. It reconstructs the confusion matrices and checks the published CSVs. It regenerates Figure 2 from the 28 recalculated means and compares the entire SVG with the published plot. For Figure 3 it checks the training and test counts, model order, 28 site scores and highlighted leaders. The seven models produced **336 classifier fits** (7 models × 4 label counts × 4 sites × 3 draws). The checker also confirms that reordering all training clips left predictions unchanged.

| File | What it contains |
| --- | --- |
| [clips.csv](splits/clips.csv) | One row per retained video. The zero-based clip ID indexes the cache. Source index is the zero-based row in the original manifest before deduplication. |
| [training_order.csv](splits/training_order.csv) | One column per held-out site and seed. Take the first 150, 600, 2,400 or all nonempty IDs. |
| [predictions](results/predictions) | Seven gzip-compressed CSVs. Each pairs a clip ID and draw with the predicted behavior at all four label counts. Join the ID to the clip index for the true label and site. |
| [summary.csv](results/summary.csv) | All 28 combinations of model and label count, with four site scores, worst-site F1, pooled F1 and sensitivity measures. |
| [by_draw.csv](results/by_draw.csv) | Training size, test size, behavior coverage, macro-F1 and accuracy for each fit. |
| [behaviors.csv](results/behaviors.csv) | Test support, F1 and recall for every behavior by model, label count and site. An empty value means a behavior is absent at that site. |
| [compute.csv](results/compute.csv) | Feature dimensions, checksums and measured timings. V-JEPA-L reused verified frozen features, so its new extraction fields are empty. |
| [Temporal predictions](results/temporal) | Three compressed CSVs pairing each original prediction with predictions for the same clip after shuffling, repeating one frame or removing color. |
| [Temporal scores](results/temporal/summary.csv) | Macro-F1 at each site, the four-site mean and its change from the original in percentage points. |
| [Temporal behavior scores](results/temporal/behaviors.csv) | Example counts, F1, change in F1 and recall for each model, site, input and behavior. |

## 2. Understand the splits

[ChickenVerse](https://github.com/amirivojdan/ChickenVerse#farms) uses different identifiers in its filenames and paper. We used the paper identifiers, grouping the two collections from the same JARTU research pens. The authors’ five-fold benchmark and this four-group analysis use different protocols.

| Test group | Paper ID | Filename prefix | All training labels | Test clips |
| --- | --- | --- | ---: | ---: |
| JARTU | F01, F05 | F05, F04 | 8,849 | 6,386 |
| F02 | F02 | F01 | 12,387 | 2,848 |
| F03 | F03 | F02 | 12,313 | 2,922 |
| F04 | F04 | F03 | 12,156 | 3,079 |

Of the original 15,250 clips, we kept one copy of each byte-identical group with consistent behavior labels and removed every member of groups with conflicting labels. We compared hashes for candidates with matching file size and ZIP CRC. This removed 15 clips. Each retained clip appears in one test fold. Original recording and individual bird identifiers are incomplete, so nearby observations within a site may remain correlated.

For each fold, we ordered the eligible clips by their original manifest index, then shuffled with Python's `random.Random` using seeds 234, 235 and 236. A label is one behavior tag for a whole clip. Sampling used no class information. Four of the twelve 150-clip draws omitted one or more behaviors. All twelve 600-clip draws covered all 15. The full-budget permutations reuse the same examples and count as one training set per site.

## 3. Rebuild the video features

The study used Python 3.12, a 16 GB NVIDIA RTX 5080 and CUDA 12.8 PyTorch wheels. Allow about 37 GB for the frame cache in addition to the archive, weights and feature files. The commands below use PowerShell. On Linux, activate with `source .venv/bin/activate`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r reproducibility/requirements.txt
python -m pip check
```

Download [ChickenAct.zip from Zenodo](https://zenodo.org/records/20672799/files/ChickenAct.zip?download=1) and save it as `data/ChickenAct.zip`. Keep the archive intact. The scripts write intermediate files to `.work/` and leave the published results untouched.

```sh
python reproducibility/prepare.py data/ChickenAct.zip
python reproducibility/download.py
python reproducibility/extract.py
```

[Preparation](prepare.py) checks the archive fingerprint and decodes each retained clip once with four workers. For a clip with *n* frames, take 16 equally spaced positions from 0 to *n* − 1, round each to the nearest index and repeat indices where needed. PyAV converts each selected frame to RGB at 224 × 224. Both preparation and extraction check the complete RGB fingerprint.

[Download](download.py) verifies the SHA-256 hashes of [the checkpoint files](weights.json) and the pinned upstream model definitions. The repository does not redistribute the videos, third-party model code or weights. Review each upstream model's terms before use. Download and extraction both accept `--models` followed by one or more IDs from the table.

### Video encoders

| Model and paper | ID and weights | Input and feature extraction |
| --- | --- | --- |
| [V-JEPA-L](https://arxiv.org/abs/2404.08471) | [vjepa-l](https://github.com/facebookresearch/jepa) | 16 × 224. Released ViT-L/16 target encoder, no predictor. |
| [V-JEPA 2.1-B](https://arxiv.org/abs/2603.14482) | [vjepa21-b](https://github.com/facebookresearch/vjepa2) | 16 × 224. Distilled EMA encoder with the released 384 reference grid and interpolated rotary positions. |
| [VideoMAE V2-B](https://arxiv.org/abs/2303.16727) | [videomaev2-b](https://huggingface.co/OpenGVLab/VideoMAE2/tree/main/distill) | 16 × 224. Kinetics-710 distilled checkpoint with action supervision. Pool before the classifier and post-pooling normalization. |
| [V-JEPA 2-L](https://arxiv.org/abs/2506.09985) | [vjepa2-l](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) | 16 × 256. Vision encoder of the fpc64 checkpoint. |
| [VideoMAE-B](https://arxiv.org/abs/2203.12602) | [videomae-b](https://huggingface.co/MCG-NJU/videomae-base) | 16 × 224. All patches visible. No decoder. |
| [InternVideo2-B](https://arxiv.org/abs/2403.15377) | [internvideo2-b](https://huggingface.co/OpenGVLab/InternVideo2_distillation_models/tree/main/stage1/B14/B14_dist_1B_stage2) | Two consecutive 8 × 224 halves to fit the learned temporal grid. Combine all patches after encoding. No attention across the midpoint. |
| [VideoPrism-B](https://arxiv.org/abs/2402.13217) | [videoprism-b](https://huggingface.co/google/videoprism-base-f16r288) | 16 × 288. Pinned [Transformers conversion](https://huggingface.co/docs/transformers/model_doc/videoprism) with final spatiotemporal features. |

Models receive the same source frames. Bilinear resizing to 256 or 288 adds no extra source detail. We scale RGB to [0, 1] and apply ImageNet normalization except for VideoPrism, which receives [0, 1] values directly. The [model wrappers](models.py) omit task heads, prefix tokens and projectors. PyTorch scaled dot-product attention replaces eager attention in the two OpenGVLab models, with optional third-party fused kernels disabled. On one real clip the pooled FP32 vectors had cosine similarity above 0.999999 to the eager CPU implementations.

[Extraction](extract.py) uses evaluation mode, BF16 autocasting and no gradients. Each new encoder has a five-minute allowance for loading, warming up and running two exact checks on the same real input. Patch tensors and pooled vectors must match. The production pass rechecks its first batch, hashes every input and verifies that the weights remain unchanged. The single stored vector per clip is the FP32 mean of all BF16 patch features across space and time. Its width is 1,024 for the Large models and 768 for the Base models.

## 4. Fit and compare the classifiers

```sh
python reproducibility/classify.py
python reproducibility/check_results.py --compare .work/results
```

The [CPU classifier](classify.py) subtracts the feature mean calculated using the selected training clips, then divides each centered vector by its L2 norm with a floor of 10⁻¹². It fits one-hot targets by ridge regression in FP64 with an unpenalized intercept. We minimize the sum of squared errors plus the sum of squared weights (λ = 1). The solver chooses the smaller Gram matrix. Prediction uses the largest class score. There are no training epochs or hyperparameter searches. Repeated solves must match exactly in objective value, coefficients, intercept and predictions.

For each site and draw, we compute F1 for every observed behavior and take their arithmetic mean. F02 contains no feeding examples, so its average uses 14 behaviors. An incorrect feeding prediction still counts as a miss for the actual class. For Figure 2 we average the three draws within each site, then take the unweighted mean of the four sites. The pooled score instead combines all four confusion matrices before calculating macro-F1. The common-14 score excludes feeding from the class average at every site. All scores are percentages.

The comparison command reports differences from the saved scores in percentage points. Exact repeats apply within a fixed runtime. A different GPU, decoder or numerical library can change the vectors or predictions. The scripts stop if the archived split or RGB fingerprint changes. Extraction times reflect a shared GPU and varying I/O waits, so they should not be used as isolated latency measurements.

The original study reused the released V-JEPA-L features and extracted the other six video encoders for this comparison. The packaged CPU classifier reproduced all 336 saved fits from their frozen vectors. The full extraction command regenerates features for all seven models.

## 5. Temporal sensitivity

We selected the three models with the highest four-site mean macro-F1 using all training labels. We examined F03 separately because VideoMAE V2-B led there while V-JEPA-L led at the other three sites. F03 is part of the four-site mean. This is an exploratory analysis of the same test clips.

For each model and held-out site, we fit the ridge classifier on all original training clips in the order given by seed 234. We verified that its predictions matched all three published training orders. We kept the encoder, feature centering and classifier fixed across four inputs.

| Test input | Construction |
| --- | --- |
| Original video | Reuse the original features for the 16 sampled frames. |
| Shuffled frames | In clip ID order, draw one permutation per clip with `numpy.random.default_rng(234)` and `permutation(16)`. Use the same permutation for all three models. |
| Repeated frame | Use 16 copies of the eighth sampled frame. This removes motion and the other views of the bird. |
| Grayscale | Keep the original order. Replace each RGB channel with `(299R + 587G + 114B + 500) // 1000` before normalization. |

The [checker](check_results.py) matches all 45,705 original predictions to the full training results by clip ID, recomputes the scores for all four inputs and regenerates Figure 4. For the walking example, filter [VideoMAE V2-B predictions](results/temporal/videomaev2-b.csv.gz) to `site=F03` and `behavior=walking`. Count the labels in the `original` and `shuffled` columns. We calculated differences before rounding the displayed scores.

To repeat the [sensitivity experiment](temporal_sensitivity.py) after section 3, run the following commands.

```sh
python reproducibility/temporal_sensitivity.py prepare
python reproducibility/temporal_sensitivity.py evaluate
```

The first command verifies the frames and original feature hashes, fits each classifier twice on CPU and checks its predictions. The second runs the frozen encoders on the three altered inputs and scores them. It checks the original features on real batches from every site and requires identical repeated outputs on the warm-up batch. A different numerical environment may fail the exact checks. Results go to `.work/temporal_sensitivity/`. Use `python reproducibility/temporal_sensitivity.py report` to score cached features again without the GPU.

## 6. Regenerate the figures

You can rebuild Figures 2 and 4 from the published score tables with Python alone.

```sh
python reproducibility/figures.py --scores-only
```

To rebuild all four figures, prepare the frame cache as described in section 3. Figures 1 and 3 use NumPy and Pillow from [requirements.txt](requirements.txt).

```sh
python reproducibility/figures.py
```

The [figure script](figures.py) writes four standalone SVGs to `.work/figures/`. Text and shapes remain scalable. Figures 1 and 3 embed the 224 × 224 frames from the cache as lossless PNGs. Figure 1 illustrates the shared workflow. Figure 2 plots mean macro-F1 across sites (`macro_f1_pct`) at each training set size.

Figure 3 uses the `all` rows of [summary.csv](results/summary.csv). Each column reports performance on the held-out site after the classifier used every labeled clip from the other three sites. The rows follow mean macro-F1 from highest to lowest. Dark green marks the highest score at each site. The lowest site score for each model is recorded in `worst_site_pct`.

To measure how much a behavior contributes to the F03 macro-F1 gap, subtract V-JEPA-L’s F1 from VideoMAE V2-B’s F1 for that behavior and divide by 15, the number of observed behaviors. Litter scratching, feeding and head scratching contributed 6.60 percentage points of the 12.93-point gap. We used unrounded scores for these calculations.

Figure 4 uses the `mean_macro_f1_pct` and `F03` columns in the [temporal scores](results/temporal/summary.csv). The two panels use the same scale. After shuffling, the same three behaviors contributed 1.45 points of the remaining 3.25-point gap.

## Data credits and figure sources

Ahmad Amirivojdan, Amin Nasiri, Chetan Badgujar, Shawn Hawkins, Yang Zhao and Hao Gan released [ChickenVerse on Zenodo](https://doi.org/10.5281/zenodo.20672799). We adapted the [original metadata](https://github.com/amirivojdan/ChickenVerse/blob/5a28f8db426c2fb93bdb7c4cb54b02bbb3b4e15f/stats/action_recognition/dataset_stats_per_clip.csv) by deduplicating clips, using the published farm mapping, combining the two JARTU collections, and replacing the original split with our held-out groups and training orders.

Figures 1 and 3 use sampled and resized frames from the `wing_flapping` directory. Figure 1 uses `F04_00011.mp4` (JARTU) at sampled positions 1, 10 and 16. Figure 3 uses `F04_00011.mp4`, `F01_00043.mp4`, `F02_00020.mp4` and `F03_00044.mp4` in site order. The figures and adapted data, including split files and per-clip prediction tables, are shared under the source [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-nc-sa/4.0/).
