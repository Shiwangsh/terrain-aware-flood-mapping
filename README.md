# Where Do Radar Flood Maps Fail?

**Comparing clustering and CNNs across water amount and terrain on Sen1Floods11**

Shiwangsh KC and Aaditya Ghimire · CS 7830 Machine Learning final project · Wright State University

## What this project does

Flood-mapping benchmarks rank methods by one overall score. We test whether that score hides where methods fail.
We compare four methods on the 446 hand-labeled chips of [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11),
using Sentinel-1 radar (VV, VH) only:

1. **K-means per chip** (k = 2, fit separately on every chip)
2. **Pooled K-means** (k = 3, fit once on pixels from all training chips; k chosen on validation)
3. **U-Net from scratch** (ResNet-34 encoder, random weights)
4. **U-Net pretrained** (same network, ImageNet encoder weights)

We then break the scores down by how much water a chip has and by terrain. Sen1Floods11 has no elevation data,
so we add slope from the Copernicus GLO-30 elevation model and group chips by their median slope.

## Main results (test set, water IoU)

| Method | Test | Bolivia (unseen) | Flat chips | Hilly + mountainous chips |
|---|---|---|---|---|
| K-means per chip | 0.234 | 0.435 | 0.320 | 0.027 |
| Pooled K-means | 0.522 | 0.553 | 0.550 | 0.199 |
| U-Net (scratch) | 0.684 | 0.738 | 0.712 | 0.399 |
| U-Net (pretrained) | 0.677 | 0.715 | 0.709 | 0.385 |

- The U-Nets beat the best clustering method by about 16 IoU points, mainly by finding more water.
- ImageNet pretraining makes no measurable difference.
- Every method does worse on chips with little water and on hilly and mountainous ground.
- 93.5% of the test water is on flat chips, so these failures barely move the overall score.
- Only 7 test chips are hilly or mountainous, so the terrain results are case studies, not firm estimates.

The full write-up is in `CS7830_Final_Report.pdf`.

## Files

| File | What it is |
|---|---|
| `flood_mapping_project_main.ipynb` | All code, with the outputs from our final Colab run |
| `CS7830_Final_Report.pdf` | Final report |

## How to run

The notebook runs top to bottom in Google Colab, Kaggle or local Jupyter with no edits.

1. Open `flood_mapping_project_main.ipynb` in Colab.
2. For Part D (U-Net training), set **Runtime > Change runtime type > T4 GPU**. Parts A–C and E also run on CPU.
3. Run all cells. In Colab the data is saved to `MyDrive/sen1floods11` on Google Drive, so later runs reuse it.

What the notebook downloads on its own (no accounts needed):
- Sen1Floods11 hand-labeled radar, labels and splits from the public `sen1floods11` Google Cloud bucket
- Copernicus GLO-30 elevation tiles from the public `copernicus-dem-30m` AWS bucket

Approximate run time on a free Colab T4: a few minutes for downloads and elevation on the first run,
and about 8–9 minutes to train each U-Net. Trained models are saved and reloaded on later runs
(set `FORCE_RETRAIN = True` to train again).

Main packages: `rasterio`, `google-cloud-storage`, `scikit-learn`, `pandas`, `matplotlib`, `torch`,
`segmentation-models-pytorch`. The notebook installs the ones Colab does not already have.

## Notebook outline

| Part | Contents |
|---|---|
| A | Download, splits, example chips, class imbalance |
| B | Scoring code and the two K-means baselines |
| C | Elevation, slope and chip-level terrain groups |
| D | U-Net training (scratch and pretrained) |
| E | Final tables and figures for all four methods |
| F | Future work: leave-India-out experiment (not run) |

Two experiments are in the notebook but switched off and not part of the report: slope as a third
model input (`SLOPE_INPUT`) and leave-India-out (`LEAVE_INDIA_OUT`).

## Notes

- Each U-Net was trained with one random seed, and GPU training is not bit-for-bit reproducible,
  so a re-run can differ by a point or two of IoU.
- Data, elevation files and trained model weights are not stored in this repository. The notebook
  downloads or recreates them.

## References

- D. Bonafilia, B. Tellman, T. Anderson, and E. Issenberg, "Sen1Floods11: A georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1," CVPR Workshops, 2020.
- European Space Agency, Copernicus DEM GLO-30, 2021.
- P. Iakubovskii, Segmentation Models PyTorch, 2019.
