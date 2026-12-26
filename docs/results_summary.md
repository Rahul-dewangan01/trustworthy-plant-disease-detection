# Experimental Results Summary

> Automatically generated strictly from measured experimental logs, CSVs, and JSON outputs.

## 1. Experimental Setup

- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (7.996 GB VRAM)
- **PyTorch / CUDA**: 2.5.1+cu121 (CUDA 12.1)
- **Training Precision**: AMP Mixed Precision (`True`), Initial Batch Size `16`
- **Optimizer & Schedule**: AdamW + Cosine Annealing (label smoothing `0.1`, seed `42`)

## 2. Dataset Statistics

- **Mapped Common Classes**: 27
- **PlantVillage (Mapped Lab Domain)**: 36866 images (Train: 25806, Val: 5530, In-Domain Test: 5530)
- **PlantDoc (Mapped Field Domain)**: 2914 images (Calibration Subset: 729, Disjoint OOD Test: 2185)
- **Corrupted / Unreadable Images Skipped**: PlantVillage=0, PlantDoc=0

## 3. Architecture Comparison & Lab-to-Field Generalization Gap

| model           | display_name    | family   |   pv_val_acc |   pv_val_macro_f1 |   pv_test_acc |   pv_test_macro_f1 |   pd_ood_acc |   pd_ood_macro_f1 |   pd_ood_precision |   pd_ood_recall |   generalization_gap |   macro_f1_gap |   relative_drop_pct |   total_params |   params_m |   gflops |   inference_ms |   throughput_img_s |   temperature |   ece_before |   ece_after |   mc_mean_entropy |   rejection_auroc |   accepted_acc_at_thr |   coverage_at_thr |
|:----------------|:----------------|:---------|-------------:|------------------:|--------------:|-------------------:|-------------:|------------------:|-------------------:|----------------:|---------------------:|---------------:|--------------------:|---------------:|-----------:|---------:|---------------:|-------------------:|--------------:|-------------:|------------:|------------------:|------------------:|----------------------:|------------------:|
| resnet50        | ResNet-50       | CNN      |      0.99566 |           0.99323 |       0.99693 |            0.99496 |      0.22288 |           0.2089  |            0.35255 |         0.23198 |              0.77405 |        0.78606 |               77.64 |       23563355 |      23.56 |   8.2635 |          5.548 |             180.24 |       1.31852 |      0.29962 |     0.15629 |            2.4242 |           0.66223 |               0.39932 |           0.1341  |
| deit_tiny       | DeiT-Tiny       | ViT      |      0.99675 |           0.99583 |       0.9962  |            0.99392 |      0.16201 |           0.14495 |            0.25505 |         0.16739 |              0.83419 |        0.84897 |               83.74 |        5529627 |       5.53 |   2.1493 |          5.9   |             169.48 |       1.45435 |      0.54574 |     0.29892 |            2.5549 |           0.62098 |               0.28369 |           0.06453 |
| efficientnet_b0 | EfficientNet-B0 | CNN      |      0.99801 |           0.99714 |       0.99801 |            0.99723 |      0.13227 |           0.1225  |            0.26738 |         0.15803 |              0.86574 |        0.87473 |               86.75 |        4042135 |       4.04 |   0.7693 |          7.696 |             129.93 |       1.45123 |      0.46224 |     0.25096 |            2.4395 |           0.6098  |               0.18699 |           0.05629 |

- **Best Baseline Architecture on PlantDoc OOD**: **ResNet-50** (PlantDoc OOD Accuracy = 22.29%, Macro-F1 = 20.89%, Generalization Gap = 77.41 pp).

## 4. Augmentation Ablation Findings (A0–A5)

| config_id                 | config_name                | model           |   pv_test_acc |   pv_test_macro_f1 |   pd_ood_acc |   pd_ood_macro_f1 |   generalization_gap |   ood_improvement |
|:--------------------------|:---------------------------|:----------------|--------------:|-------------------:|-------------:|------------------:|---------------------:|------------------:|
| A0_baseline               | A0: Baseline               | efficientnet_b0 |       0.99801 |            0.99723 |      0.13227 |           0.1225  |              0.86574 |           0       |
| A1_color_jitter           | A1: Colour Jitter          | efficientnet_b0 |       0.99711 |            0.99583 |      0.16568 |           0.14171 |              0.83143 |           0.03341 |
| A2_background_replacement | A2: Background Replacement | efficientnet_b0 |       0.99801 |            0.99667 |      0.19359 |           0.16441 |              0.80442 |           0.06132 |
| A3_randaugment            | A3: RandAugment            | efficientnet_b0 |       0.99837 |            0.99752 |      0.17849 |           0.16692 |              0.81988 |           0.04622 |
| A4_mixup_cutmix           | A4: MixUp / CutMix         | efficientnet_b0 |       0.99873 |            0.99803 |      0.18352 |           0.1508  |              0.81521 |           0.05125 |
| A5_combined               | A5: All Combined           | efficientnet_b0 |       0.99801 |            0.9971  |      0.26957 |           0.24636 |              0.72844 |           0.1373  |

- **Best Augmentation Configuration**: **A5: All Combined** (PlantDoc OOD Accuracy = 26.96%, OOD Improvement vs. A0 = +13.73 pp).

## 5. Confidence Calibration (Temperature Scaling & ECE)

| model           | ablation_id   |   temperature |   ece_before |   ece_after |   mce_before |   mce_after |   nll_before |   nll_after |   brier_before |   brier_after |
|:----------------|:--------------|--------------:|-------------:|------------:|-------------:|------------:|-------------:|------------:|---------------:|--------------:|
| resnet50        | A0_baseline   |       1.31852 |      0.29962 |     0.15629 |      0.52967 |     0.46454 |      3.19438 |     2.94379 |        1.02173 |       0.93736 |
| efficientnet_b0 | A0_baseline   |       1.45123 |      0.46224 |     0.25096 |      0.77413 |     0.6419  |      3.85721 |     3.29624 |        1.20879 |       1.02748 |
| deit_tiny       | A0_baseline   |       1.45435 |      0.54574 |     0.29892 |      0.71088 |     0.3923  |      4.02286 |     3.34506 |        1.28622 |       1.04654 |
| efficientnet_b0 | A5_combined   |       1.24154 |      0.25268 |     0.1369  |      0.44542 |     0.2598  |      2.85105 |     2.69251 |        0.94385 |       0.88905 |

Note: Temperature scaling was fitted strictly on the held-out PlantDoc calibration subset, never on OOD test labels. Softmax confidence reflects model probability estimates rather than a formal guarantee of correctness.

## 6. Selective Prediction / Uncertainty Rejection (Threshold = 0.65)

|   threshold |   accepted_count |   rejected_count |   coverage |   rejection_rate |   accepted_accuracy |    risk |   auroc_confidence |   auroc_entropy | model           | ablation_id   |   mean_mc_entropy |   mean_mc_mi |   mean_mc_std |
|------------:|-----------------:|-----------------:|-----------:|-----------------:|--------------------:|--------:|-------------------:|----------------:|:----------------|:--------------|------------------:|-------------:|--------------:|
|        0.65 |              293 |             1892 |    0.1341  |          0.8659  |             0.39932 | 0.60068 |            0.66223 |         0.65839 | resnet50        | A0_baseline   |           2.4242  |      0.00582 |       0.02768 |
|        0.65 |              123 |             2062 |    0.05629 |          0.94371 |             0.18699 | 0.81301 |            0.6098  |         0.57893 | efficientnet_b0 | A0_baseline   |           2.43954 |      0.01653 |       0.04437 |
|        0.65 |              141 |             2044 |    0.06453 |          0.93547 |             0.28369 | 0.71631 |            0.62098 |         0.58579 | deit_tiny       | A0_baseline   |           2.55485 |      0.04551 |       0.08569 |
|        0.65 |              204 |             1981 |    0.09336 |          0.90664 |             0.5049  | 0.4951  |            0.66358 |         0.6568  | efficientnet_b0 | A5_combined   |           2.26602 |      0.01597 |       0.04572 |

## 7. Grad-CAM & Shortcut Learning Observations

- Evaluated **24** PlantDoc OOD samples comparing `A0_baseline` vs. `A5_combined` on `efficientnet_b0`:
  - Mean Activation Inside Leaf Mask: Baseline = 58.2% vs. Augmented = 64.1%
  - Top-20% Peak Activation Inside Leaf Mask: Baseline = 59.0% vs. Augmented = 70.1%
- Grad-CAM and Attention Rollout provide visual indicators of model spatial activation rather than causal proof of reasoning.

## 8. Limitations & Conclusions

1. PlantDoc images contain multi-leaf clutter, varying camera angles, and class imbalance across real-world field photos.
2. Background replacement uses automated HSV/LAB + GrabCut leaf segmentation paired with procedural field textures rather than pixel-accurate human segmentation masks.
3. Even with post-hoc temperature scaling and confidence rejection, predictions below threshold must be deferred to agricultural experts.
