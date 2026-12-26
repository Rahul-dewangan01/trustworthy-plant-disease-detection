# Reproduction & Deployment Guide

## Prerequisites
- Windows / Linux with Python 3.10+ and an NVIDIA GPU (tested on RTX 4060 Laptop GPU, 8 GB VRAM)
- CUDA-enabled PyTorch (`torch>=2.2.0`)
- Kaggle API credentials (`~/.kaggle/kaggle.json` or `.env`)

## Step-by-Step Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify environment & CUDA GPU
python scripts/setup_environment.py
python scripts/check_gpu.py

# 3. Download, validate, map classes, split, and precompute leaf masks
python scripts/prepare_data.py

# 4. Train all 3 baseline models (ResNet-50, EfficientNet-B0, DeiT-Tiny)
python scripts/train_all.py

# 5. Run A0-A5 augmentation ablation study
python scripts/run_ablation.py

# 6. Evaluate baselines + ablations + FLOPs/latency benchmarks
python scripts/evaluate_all.py

# 7. Fit temperature scaling, run MC-Dropout, rejection curves, Grad-CAM & shortcut analysis
python scripts/calibrate.py

# 8. Generate results_summary.md and publication tables
python scripts/generate_report.py

# 9. Launch local Gradio application
python app/app.py
```

Or run the entire pipeline in one command:
```bash
python scripts/run_pipeline.py
```

## Resuming Interrupted Runs
Every training run saves `last.pt` after each epoch, `best.pt` on validation improvement, and `completed.json` on completion. Re-running `train_all.py` or `run_ablation.py` automatically skips completed runs and resumes interrupted ones.

## Hugging Face Spaces Deployment
1. Create a Gradio Space on Hugging Face (`sdk: gradio`, `app_file: app/app.py`).
2. Push repository source files (`app/`, `src/`, `config/`, `requirements.txt`, `README.md`), keeping `checkpoints/` and `data/raw/` untracked.
3. Upload trained `.pt` weights to a Hugging Face Model repo and configure `HF_MODEL_REPO` in Space environment variables.
