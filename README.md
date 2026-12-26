# Trustworthy Plant Disease Detection Under Distribution Shift
### Measuring, Closing, and Explaining the Lab-to-Field Gap (PlantVillage → PlantDoc)

An end-to-end PyTorch research codebase investigating out-of-distribution (OOD) generalization, robustness augmentations, uncertainty quantification, confidence calibration, and visual explainability for automated plant disease diagnosis.

## Core Research Questions

1. **Generalization Gap**: How severe is the accuracy and Macro-F1 drop when models trained on lab-controlled **PlantVillage** images are evaluated on real-world **PlantDoc** field photographs?
2. **CNN vs. Vision Transformer Robustness**: How do **ResNet-50**, **EfficientNet-B0**, and **DeiT-Tiny** compare in OOD accuracy, FLOPs, parameter count, and CUDA inference latency?
3. **Domain-Shift Mitigation (A0–A5 Ablation)**: Which augmentation strategies (Color Jitter, Random Background Replacement, RandAugment, MixUp/CutMix, and All Combined) best close the lab-to-field gap?
4. **Uncertainty & Selective Rejection**: Do **Temperature Scaling** (fitted strictly on a held-out calibration split) and **MC-Dropout** enable reliable uncertainty estimation and selective abstention (`"I don't know. Please consult an agricultural expert."`)?
5. **Explainability & Shortcut Learning**: Do **Grad-CAM** and **Attention Rollout** reveal reliance on plain lab backgrounds vs. diseased leaf lesions, and does augmentation shift activation onto leaf regions?

## Quick Start

### 1. Environment & GPU Verification
```bash
pip install -r requirements.txt
python scripts/setup_environment.py
python scripts/check_gpu.py
```

### 2. Run Complete Pipeline (or Individual Stages)
Master command:
```bash
python scripts/run_pipeline.py
```

Stage-by-stage commands:
```bash
python scripts/prepare_data.py
python scripts/train_all.py
python scripts/run_ablation.py
python scripts/evaluate_all.py
python scripts/calibrate.py
python scripts/generate_report.py
python app/app.py
```

### 3. Launch Gradio Web Application
```bash
python app/app.py
```
Open `http://127.0.0.1:7860` in your browser to upload leaf images, switch models, adjust rejection thresholds, and inspect calibrated confidence + Grad-CAM / Attention Rollout explanations.

## Hugging Face Spaces Deployment
1. Do **not** commit large `.pt` checkpoints or `data/raw/` to GitHub (excluded via `.gitignore`).
2. Upload trained `best.pt` weights and `temperature_*.json` files to a Hugging Face Model Hub repository and set `HF_MODEL_REPO=your-username/plant-disease-robustness-weights` in Space Secrets/Variables.
3. Point the Space entry point to `app/app.py` (using `requirements.txt` and `README.md`).

> **Disclaimer**: This software is an academic research prototype and is **not** a substitute for professional agricultural or plant pathological diagnosis.
