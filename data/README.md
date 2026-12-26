# Dataset Directory Guide

This directory stores the source (laboratory) and target (real-world field) datasets used to study lab-to-field distribution shift in plant disease classification.

## Structure

- `raw/plantvillage/`: PlantVillage dataset (~54,303 images, 38 classes, plain studio/lab backgrounds).
- `raw/plantdoc/`: PlantDoc dataset (~2,598 field images, 27 classes, complex real-world backgrounds).
- `background_images/`: Diverse non-target outdoor/field/soil/foliage background textures used by the A2 and A5 random background replacement pipeline.
- `processed/leaf_masks/`: Cached binary/soft foreground leaf masks extracted from PlantVillage images for background replacement and shortcut-learning analysis.
- `splits/`: Reproducible CSV manifests and JSON metadata:
  - `class_mapping.json`: Explicit verified mapping between PlantVillage (38 classes) and PlantDoc (27 classes) and documented exclusions.
  - `plantvillage_splits.csv`: Stratified 70% train / 15% validation / 15% in-domain test splits.
  - `plantdoc_splits.csv`: Disjoint 25% held-out calibration subset and 75% OOD evaluation test set.
  - `dataset_stats.json`: Image counts, class distributions, and corrupted image audit.

## Download Sources

- **PlantDoc**: Publicly hosted at `https://github.com/pratikkayal/PlantDoc-Dataset` (cloned or downloaded into `data/raw/plantdoc/`).
- **PlantVillage**: Available via Kaggle (`abdallahalidev/plantvillage-dataset`, `emmarex/plantdisease`, or `mohitsingh1804/plantvillage`) or TensorFlow Datasets / Mendeley Data. Run `python scripts/prepare_data.py` to download (when Kaggle credentials are configured) or organize local archives automatically.
