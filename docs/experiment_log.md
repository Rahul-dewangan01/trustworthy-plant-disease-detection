# Experiment Log

| Run ID | Architecture | Augmentation | Status | Best PV Val Acc | Measured PV Test Acc | Measured PD OOD Acc |
|---|---|---|---|---:|---:|---:|
| Baseline-1 | ResNet-50 | A0_baseline | Completed (8 epochs) | 99.57% | 99.69% | 22.29% |
| Baseline-2 | EfficientNet-B0 | A0_baseline | Completed (8 epochs) | 99.80% | 99.80% | 13.23% |
| Baseline-3 | DeiT-Tiny | A0_baseline | Completed (8 epochs) | 99.67% | 99.62% | 16.20% |
| Ablation-A1 | EfficientNet-B0 | A1_color_jitter | Completed (8 epochs) | 99.64% | 99.71% | 16.57% |
| Ablation-A2 | EfficientNet-B0 | A2_background_replacement | Completed (8 epochs) | 99.69% | 99.80% | 19.36% |
| Ablation-A3 | EfficientNet-B0 | A3_randaugment | Completed (8 epochs) | 99.53% | 99.84% | 17.85% |
| Ablation-A4 | EfficientNet-B0 | A4_mixup_cutmix | Completed (8 epochs) | 99.84% | 99.87% | 18.35% |
| Ablation-A5 | EfficientNet-B0 | A5_combined | Completed (8 epochs) | 99.71% | 99.80% | 26.96% |
