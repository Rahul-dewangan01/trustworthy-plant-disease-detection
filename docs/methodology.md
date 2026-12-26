# Research Methodology

## 1. Domain Shift Formulation
- **Source Domain ($\mathcal{D}_S$)**: PlantVillage laboratory dataset — single excised leaves placed on uniform studio surfaces under controlled lighting. Split 70% train / 15% validation / 15% in-domain test via stratified sampling (`seed=42`).
- **Target OOD Domain ($\mathcal{D}_T$)**: PlantDoc field dataset — real-world agricultural photographs featuring cluttered canopies, soil, variable sun glare, occlusions, and diverse viewpoints. Split into a disjoint 25% held-out calibration subset and 75% OOD evaluation test set.
- **Explicit Class Alignment**: Only genuinely matching crop-disease pairs shared between PlantVillage (38 classes) and PlantDoc (27 classes) are retained; unmatched classes are explicitly excluded and documented in `data/splits/class_mapping.json`.

## 2. Backbone Architectures
1. **ResNet-50** (`resnet50`, CNN, ImageNet-pretrained)
2. **EfficientNet-B0** (`efficientnet_b0`, lightweight mobile CNN, ImageNet-pretrained)
3. **DeiT-Tiny** (`deit_tiny_patch16_224`, Vision Transformer, ImageNet-pretrained)

All models share AdamW optimization, Cosine Annealing with linear warmup, label smoothing ($\epsilon = 0.1$), AMP mixed precision, and early stopping on PlantVillage validation accuracy.

## 3. Controlled Augmentation Ablations (A0–A5)
- **A0 (Baseline)**: RandomResizedCrop + RandomHorizontalFlip + ImageNet normalization.
- **A1 (Colour Jitter)**: A0 + brightness/contrast/saturation/hue perturbations.
- **A2 (Random Background Replacement)**: Hybrid LAB border-distance + HSV/chroma + GrabCut leaf segmentation, composited onto diverse outdoor field/soil/canopy textures with Gaussian edge feathering.
- **A3 (RandAugment)**: A0 + `RandAugment(num_ops=2, magnitude=9)`.
- **A4 (MixUp / CutMix)**: A0 + batch-level MixUp ($\alpha=0.4$) and CutMix ($\alpha=1.0$) with soft-target cross-entropy.
- **A5 (All Combined)**: Combines background replacement, colour jitter, RandAugment, and MixUp/CutMix.

## 4. Calibration, Uncertainty & Explainability
- **Temperature Scaling**: Single scalar $T > 0$ optimized via L-BFGS NLL minimization strictly on the held-out PlantDoc calibration subset.
- **MC-Dropout**: $N=20$ stochastic forward passes with dropout active and normalization layers frozen in eval mode to compute predictive entropy and mutual information.
- **Selective Rejection**: Threshold sweeps over calibrated maximum probability produce risk-coverage curves and AUROC.
- **Visual Explainability**: Grad-CAM (CNNs) and Attention Rollout (DeiT-Tiny) paired with quantitative inside-leaf vs. background activation ratios. Saliency maps indicate visual regions associated with predictions rather than causal proof.
