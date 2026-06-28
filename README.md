# Diabetic Retinopathy Severity Classifier

A 5-class severity classifier for diabetic retinopathy (DR) on retinal
fundus images, with Grad-CAM visualisation and a Gradio demo. Trained
on the APTOS 2019 Blindness Detection dataset.

Severity scale (the standard ICDR grading):

| Class | Name |
|-------|------|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## Project layout

```
dr-detection/
├── data/                       downloaded via kaggle CLI
├── src/
│   ├── preprocessing.py        Ben Graham circular crop + Gaussian-blur subtraction
│   ├── visualize_preprocessing.py  side-by-side raw vs preprocessed grid
│   ├── dataset.py              APTOSDataset, stratified K-fold, albumentations
│   ├── model.py                EfficientNet-B3 backbone + softmax / ordinal head
│   ├── train.py                training loop, mixup, cosine LR, early stop, W&B
│   ├── evaluate.py             QWK, per-class F1, macro AUC, confusion matrix
│   └── gradcam.py              Grad-CAM utilities for trained model
├── notebooks/
│   ├── eda.ipynb               class distribution, image stats
│   └── results_analysis.ipynb  per-fold metrics, mistake analysis
├── models/                     fold checkpoints (gitignored)
├── results/                    confusion matrices, sample plots
├── app.py                      Gradio demo
├── requirements.txt
├── .env.example                WANDB_API_KEY etc.
└── README.md
```

## Methodology

### 1. Preprocessing — Ben Graham transform

Implemented in [src/preprocessing.py](src/preprocessing.py). Each image is:

1. cropped to the retina by thresholding the dark aperture,
2. resized to a square (default 512x512),
3. transformed with `img - 4 * GaussianBlur(img, sigma=size/30) + 128`,
4. masked to the inscribed circle (corners are non-diagnostic noise).

This is the canonical recipe from Ben Graham's 2015 Kaggle DR solution
and the basis of every APTOS top-10 submission. It dramatically
reduces inter-camera variation and amplifies microaneurysms/exudates.

Run:
```bash
python -m src.visualize_preprocessing --n 5
```
to write `results/samples/ben_graham_grid.png` showing five raw images
(one per class) next to their preprocessed versions.

### 2. Train / val splitting

Stratified 5-fold CV on `diagnosis` (see `make_folds` in
[src/dataset.py](src/dataset.py)). The class distribution in APTOS is
heavily skewed toward class 0 (~49%) and class 1 is rare (~10%);
stratification is essential.

### 3. Model

EfficientNet-B3 from `timm` (`tf_efficientnet_b3.ns_jft_in1k`),
ImageNet-pretrained, with the classifier replaced by a 5-way linear
softmax head ([src/model.py](src/model.py)).

### 4. Loss — softmax vs ordinal regression

Two heads are implemented and easy to swap:

- **softmax** (default): weighted cross-entropy with inverse-frequency
  class weights.
- **ordinal**: K-1 cumulative binary heads (Frank & Hall 2001),
  predicting `P(y > 0)`, `P(y > 1)`, …, `P(y > 3)`. At inference the
  predicted class is `sum(p_k > 0.5)`.

DR severity is an ordered scale, and quadratic weighted kappa
penalises far-off mistakes more than near-off ones, so the ordinal
framing is theoretically a better match. The classification framing is
simpler and currently the reference baseline; we benchmark both.

### 5. Augmentation

`src/dataset.py::train_transforms` uses albumentations: rotations
(±180°), flips, mild brightness/contrast jitter, occasional CLAHE,
small shift/scale. We deliberately avoid hue/saturation shifts — the
red/orange retinal palette carries diagnostic signal.

### 6. Training

- 5-fold stratified CV
- AdamW, lr 3e-4, weight decay 1e-4
- 1-epoch linear warmup, then cosine decay
- Mixup (alpha=0.2) on inputs
- Mixed precision on CUDA
- Early stopping on val QWK with patience 5
- Best checkpoint per fold by val QWK saved to `models/fold{k}.pt`

### 7. Evaluation

Headline metric: **Cohen's quadratic weighted kappa** (the official
APTOS metric). Also reported: per-class F1, macro F1, macro one-vs-rest
ROC-AUC, and a row-normalised confusion matrix per fold under
`results/`.

### 8. Interpretability

[src/gradcam.py](src/gradcam.py) wraps `pytorch-grad-cam`. The default
target layer is `backbone.conv_head` (EfficientNet's last conv before
global pooling). Use it to overlay attribution maps on misclassified
cases — very useful for spotting whether the model is keying off
microaneurysms, optic disc artefacts, or image-quality artefacts.

### 9. Gradio demo

```bash
python app.py
```
Upload a fundus image; get class confidences and a Grad-CAM heatmap.

## Setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1     # PowerShell
pip install -r requirements.txt

# Kaggle credentials: place kaggle.json at %USERPROFILE%\.kaggle\kaggle.json
kaggle competitions download -c aptos2019-blindness-detection -p data
Expand-Archive data\aptos2019-blindness-detection.zip data\aptos2019-blindness-detection

cp .env.example .env             # then fill in WANDB_API_KEY
```

> **Python version note.** The project targets Python 3.11 / 3.12.
> PyTorch and timm wheels for Python 3.14 may not be available yet at
> the time of writing — use 3.11 or 3.12 for the training environment.

## Quick start

1. Visualize preprocessing on five samples:
   ```bash
   python -m src.visualize_preprocessing --n 5
   ```
2. Smoke-test the pipeline (200 samples, 2 epochs, single fold):
   ```bash
   python -m src.train --smoke-test
   ```
3. Train one fold full schedule:
   ```bash
   python -m src.train --folds 0 --epochs 25
   ```
4. Full 5-fold CV:
   ```bash
   python -m src.train --folds 0 1 2 3 4 --epochs 25
   ```
5. Ordinal-regression variant:
   ```bash
   python -m src.train --folds 0 --head ordinal
   ```
6. Launch the Gradio demo (uses `models/fold0.pt` by default):
   ```bash
   python app.py
   ```

## Research extensions worth exploring

- **Ordinal vs categorical framing.** This repo includes both heads.
  Open question: does the ordinal head reduce the rate of
  far-off-diagonal QWK-costly errors, especially under class imbalance?
- **Robustness to camera/quality variation.** APTOS images come from
  multiple Indian clinics on different fundus cameras with very
  different colour casts. Test-time stress: train on a subset of
  cameras, evaluate on held-out cameras (proxy: cluster by colour
  histogram and split). Quantify drop in QWK.
- **Federated learning across hospitals.** APTOS doesn't expose site
  metadata, but Messidor / EyePACS / IDRiD can stand in. Simulate
  per-hospital silos with FedAvg/FedProx; compare with a centrally
  trained baseline of equal data.
- **Quality-aware uncertainty.** A non-trivial fraction of fundus
  images are out-of-focus / over-exposed. Adding an explicit
  image-quality head (e.g., trained on EyeQ labels) and abstaining on
  low-quality inputs is a practical safety lever for any deployed
  screening tool.

## Disclaimer

Research / educational demo. Not a medical device. Not for clinical
use. APTOS labels themselves are noisy.
