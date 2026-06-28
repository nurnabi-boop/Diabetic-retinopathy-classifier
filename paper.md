# A Reproducible Pipeline for Diabetic Retinopathy Severity Grading on APTOS 2019: Ben Graham Preprocessing, Categorical and Ordinal Heads, and Grad-CAM Interpretation

**Author.** Project author. F:/Python/dr-detection/.
**Status.** Pipeline description and experimental protocol. The codebase is complete and unit-checked on synthetic data; full training runs on the APTOS dataset are pending and results will be reported in a follow-up revision.

---

## Abstract

Diabetic retinopathy (DR) is a leading cause of preventable blindness, and automated severity grading from retinal fundus photographs has been studied extensively since the 2015 Kaggle Diabetic Retinopathy Detection competition. The 2019 APTOS Blindness Detection challenge revived interest with a smaller (~3,662 image) but noisier corpus collected across multiple Indian clinics. We describe a reproducible PyTorch pipeline for 5-class DR severity grading on APTOS 2019 that combines (i) Ben Graham's canonical preprocessing (circular crop and Gaussian-blur subtraction), (ii) an EfficientNet-B3 backbone pretrained on ImageNet, (iii) two interchangeable output heads — a weighted-categorical softmax and a cumulative-link ordinal regression — and (iv) Grad-CAM attribution maps anchored on the final convolutional layer. The pipeline supports 5-fold stratified cross-validation, mixup, cosine learning-rate decay with linear warmup, mixed-precision training, and a Gradio demonstrator. Code is organized for direct comparison between the categorical and ordinal framings under identical training conditions. We outline an experimental protocol grounded in the official quadratic weighted kappa metric, with secondary reporting of per-class F1, macro one-vs-rest ROC-AUC, and confusion matrices. We discuss three open questions for follow-on work: the empirical benefit of ordinal regression under heavy class imbalance, robustness to inter-device variation, and the feasibility of federated training across hospitals.

**Keywords:** diabetic retinopathy, fundus imaging, EfficientNet, ordinal regression, Grad-CAM, quadratic weighted kappa, APTOS.

---

## 1. Introduction

Diabetic retinopathy is the most common microvascular complication of diabetes and the leading cause of preventable blindness in working-age adults [1]. Severity is graded clinically using the International Clinical Diabetic Retinopathy (ICDR) scale, a five-level ordinal system: 0 = no apparent retinopathy, 1 = mild non-proliferative DR, 2 = moderate, 3 = severe, 4 = proliferative DR. Manual grading is expensive, varies between graders, and does not scale to large screening programs in low-resource settings where the burden of undetected DR is highest.

Convolutional networks were first shown to reach ophthalmologist-level performance on referral-DR detection by Gulshan and colleagues [2], and a long line of competition work has refined preprocessing, augmentation, and architecture choices for fundus imagery [3, 4]. The APTOS 2019 Blindness Detection competition [5] is a useful benchmark for new work because (a) it is small enough to iterate on with modest compute, (b) the imagery exhibits the messy lighting, focus, and colour-cast variability characteristic of real screening clinics, and (c) the labels are known to be noisy, which surfaces robustness questions a cleaner benchmark would hide.

This paper documents the design of a reproducible pipeline for APTOS 2019. The contribution is not a new method but a clean, documented implementation of the strongest published recipe — Ben Graham preprocessing plus a modern EfficientNet — together with two output-head variants set up for a controlled comparison and an interpretability layer suitable for clinical sanity-checking. The repository is organized so that a single command-line flag toggles between categorical and ordinal training, and so that the smoke test (200 samples, two epochs) and the full 5-fold cross-validation run share identical code paths.

The remainder of the paper is organized as follows. Section 2 reviews related work in DR grading and ordinal classification. Section 3 describes the APTOS 2019 dataset. Section 4 details the methods, including preprocessing, augmentation, architecture, loss functions, training protocol, and evaluation. Section 5 describes the implementation. Section 6 lays out the experimental protocol. Section 7 discusses three avenues for follow-on work, and Section 8 acknowledges limitations.

---

## 2. Related Work

**End-to-end CNNs for DR.** Gulshan et al. [2] trained an Inception-v3 ensemble on a large internal dataset and achieved expert-level sensitivity and specificity for referable DR. Pratt et al. [6] were among the first to apply CNNs to the original Kaggle DR corpus. Subsequent competition solutions converged on three components: aggressive preprocessing to normalize colour and remove the camera aperture, large pretrained backbones, and heavy test-time augmentation.

**The Ben Graham preprocessing recipe.** Graham's 2015 Kaggle competition write-up [7] introduced the operation that has been the default for fundus preprocessing ever since:

> img_out = α · img − β · GaussianBlur(img, σ = size / 30) + γ,

with α = 4, β = 4, γ = 128, applied after a circular crop to the retinal disc. The Gaussian-blur subtraction acts as an unsharp filter at the scale of microaneurysms and small exudates while suppressing low-frequency lighting and colour-cast variation between cameras. Nearly every APTOS top-10 solution [8] retains some variant of this recipe.

**EfficientNet on medical images.** Tan and Le's EfficientNet family [9] balances depth, width, and input resolution under a single compound scaling coefficient and consistently dominates ResNet and DenseNet on transfer to medical imaging benchmarks at moderate input resolutions. EfficientNet-B3 in particular is widely used on APTOS as a compromise between accuracy and trainability on a single consumer GPU.

**Ordinal regression for ordered targets.** Frank and Hall [10] proposed reducing an ordinal classification problem with K classes to K − 1 binary problems: classifier k predicts P(y > k). At inference, the predicted class is the count of thresholds for which P > 0.5. Niu et al. [11] adapted this to neural networks for age estimation, and Cao et al. [12] proposed CORAL, which constrains the K − 1 thresholds to be monotone. DR severity is a natural fit for the ordinal framing because adjacent-class confusions are clinically less costly than far-off-diagonal ones, a cost structure the competition metric explicitly rewards.

**Grad-CAM for medical interpretability.** Selvaraju et al. [13] introduced Grad-CAM, which weights the feature maps of a chosen convolutional layer by their average gradient with respect to a target class. For fundus images, the last convolutional layer of an EfficientNet (`conv_head` in `timm` [14]) is the standard target — earlier layers produce maps too fine to be visually informative, and later pooling stages discard spatial structure.

---

## 3. Dataset

APTOS 2019 Blindness Detection [5] consists of 3,662 labelled retinal fundus images collected at multiple Aravind Eye Hospital sites in India under varied imaging conditions. Each image carries a single integer label in {0, 1, 2, 3, 4} corresponding to the ICDR severity grade. The test set (1,928 images) is unlabelled. We work with the labelled training split throughout, partitioned by stratified 5-fold cross-validation for internal evaluation.

The class distribution is heavily skewed (Table 1). Class 0 (no DR) is the plurality, and class 1 (mild) and class 4 (proliferative) are minorities. This imbalance motivates both the use of class weights in the loss and stratification in the cross-validation split.

**Table 1. APTOS 2019 training class distribution.**

| Class | Name | Approximate count | Fraction |
|-------|------|-------------------|----------|
| 0 | No DR | 1,805 | 49.3% |
| 1 | Mild | 370 | 10.1% |
| 2 | Moderate | 999 | 27.3% |
| 3 | Severe | 193 | 5.3% |
| 4 | Proliferative | 295 | 8.1% |

Image resolution varies between sources; original short edges range roughly from 480 to 3,400 pixels. We resize to a square 512 × 512 canvas after the Ben Graham crop, then to the model input resolution of 384 × 384 inside the augmentation pipeline.

---

## 4. Methods

### 4.1 Preprocessing

We apply the Ben Graham transform in four steps (`src/preprocessing.py`):

1. **Aperture crop.** A grayscale threshold (tol = 7 / 255) identifies the retinal disc and rejects the dark border introduced by the fundus-camera aperture. The bounding box of the suprathreshold mask is used to crop.
2. **Resize.** The cropped image is resized to 512 × 512 using `cv2.INTER_AREA`.
3. **Blur subtraction.** A Gaussian-blurred copy with σ = 512 / 30 ≈ 17.07 is computed, and the original is combined with the blurred image via `cv2.addWeighted(img, 4, blurred, −4, 128)`. The constant 128 keeps the output centred near mid-grey.
4. **Circle mask.** Pixels outside the inscribed circle of the 512 × 512 square are zeroed. The retina is roughly circular and the square corners carry no diagnostic information.

This produces a uint8 RGB image with substantially reduced inter-image colour and lighting variation, and locally amplified high-frequency structure at the scale of microaneurysms and exudates.

### 4.2 Augmentation

Augmentations are applied at training time only via `albumentations`. The chosen set (Table 2) reflects two priors specific to fundus imaging: orientation is not diagnostic (so flips and full 360-degree rotations are safe), and the retinal colour palette carries information (so we avoid hue and saturation shifts and apply only mild brightness and contrast jitter).

**Table 2. Training augmentation pipeline.**

| Transform | Parameters | Probability |
|-----------|------------|-------------|
| Resize | 384 × 384 | 1.0 |
| HorizontalFlip | — | 0.5 |
| VerticalFlip | — | 0.5 |
| Rotate | ±180° | 0.7 |
| RandomBrightnessContrast | ±0.2 each | 0.5 |
| CLAHE | clip 2.0 | 0.3 |
| ShiftScaleRotate | shift 0.05, scale 0.1 | 0.5 |
| Normalize | ImageNet mean / std | 1.0 |

The CLAHE transform introduces additional local-contrast variability that helps generalize across imaging devices, supplementing the Gaussian-blur normalization performed during preprocessing.

In addition, we apply **mixup** [15] on the input batch with α = 0.2. The mixed loss is a convex combination of the loss on the original and shuffled labels, weighted by the Beta-sampled mixing coefficient.

### 4.3 Architecture

The backbone is `tf_efficientnet_b3.ns_jft_in1k` from `timm` [14] — EfficientNet-B3 pretrained with the NoisyStudent procedure [16]. The global-average-pooled feature vector (dimension 1,536) feeds one of two heads:

- **Categorical head.** A single linear layer producing 5 logits, trained with softmax cross-entropy.
- **Ordinal head.** A single linear layer producing K − 1 = 4 logits, interpreted as P(y > k) for k = 0, …, 3 after a sigmoid, trained with binary cross-entropy against cumulative targets. At inference the predicted class is the count of logits whose sigmoid exceeds 0.5; class probabilities are recovered from the cumulative distribution by first differences and clipped to non-negative.

Both heads share the same backbone, augmentation, and optimization, which lets us isolate the contribution of the framing.

### 4.4 Loss functions

**Class weights.** Let n_k be the count of class k in the training fold. Inverse-frequency weights are computed as w_k ∝ 1 / n_k and normalized so that the mean weight is one (`src/dataset.py::class_weights`). This rescales the gradient contribution of the minority classes without altering the effective learning rate.

**Categorical loss.** Weighted softmax cross-entropy, the standard choice.

**Ordinal loss.** Binary cross-entropy on the K − 1 cumulative targets. We carry the class-weight vector through by weighting each sample's loss by w_{y_i}, which keeps the API symmetric with the categorical case. We considered the monotonicity constraint of CORAL [12] but did not impose it; the unconstrained Frank–Hall variant is a closer baseline to the categorical model and any monotonicity violations in trained weights are themselves of diagnostic interest.

### 4.5 Training protocol

- **Optimizer.** AdamW, learning rate 3 × 10⁻⁴, weight decay 1 × 10⁻⁴.
- **Schedule.** One linear-warmup epoch followed by cosine decay to zero over the remaining epochs.
- **Batch size.** 16 (chosen to fit EfficientNet-B3 at 384² on a 12 GB consumer GPU; effective batch size is the same with or without mixed precision).
- **Precision.** Automatic mixed precision via `torch.cuda.amp` on CUDA devices; full FP32 on CPU for the smoke-test mode.
- **Epochs.** 25 maximum per fold, with early stopping on validation quadratic weighted kappa, patience 5.
- **Cross-validation.** 5-fold stratified on `diagnosis`, with the same fold assignment used for both the categorical and ordinal runs to make the comparison paired.
- **Checkpointing.** The best fold checkpoint (by validation QWK) is saved to `models/fold{k}.pt` together with the full training configuration, enabling exact reproduction of the model for the Gradio demonstrator.

A `--smoke-test` flag samples a stratified subset of approximately 200 training images, runs two epochs, and bypasses early stopping. This path executes every component of the production pipeline and is the recommended sanity check before scaling to full training.

### 4.6 Evaluation

The headline metric is **Cohen's quadratic weighted kappa** (QWK), the official APTOS metric. QWK is defined as

> κ_q = 1 − (Σ_{i,j} w_{ij} O_{ij}) / (Σ_{i,j} w_{ij} E_{ij}),

where O is the observed confusion matrix, E is the matrix expected under independent marginals, and w_{ij} = (i − j)² / (K − 1)². The quadratic weighting penalises far-off-diagonal errors more heavily than adjacent-class confusions, which matches the clinical cost structure: misgrading severe DR as moderate is far less harmful than misgrading it as no DR.

We additionally report per-class F1 (so minority-class performance is not hidden by macro averaging), macro F1, macro one-vs-rest ROC-AUC on the predicted class probabilities, and the full confusion matrix per fold, both raw and row-normalized.

### 4.7 Interpretability

Grad-CAM [13] is implemented via `pytorch-grad-cam` against `backbone.conv_head` — the final 1 × 1 expansion convolution in EfficientNet-B3, which feeds the global pooling layer. We attribute against the predicted class (or any user-specified target class) and overlay the resulting 12 × 12 heatmap on the denormalized input image at 384 × 384.

Grad-CAM in its standard form supports models whose output is a single softmax over classes. The ordinal head produces K − 1 binary logits and does not slot into the standard wrapper without additional engineering; for the Gradio demonstrator we therefore use the categorical-head model. An equivalent interpretability layer for the ordinal model would attribute against an individual threshold and is left as future work.

---

## 5. Implementation

The repository is organized as follows:

```
dr-detection/
├── src/
│   ├── preprocessing.py            Ben Graham crop + Gaussian-blur subtract + circle mask
│   ├── visualize_preprocessing.py  raw vs preprocessed grid (one per class)
│   ├── dataset.py                  APTOSDataset, stratified K-fold, albumentations
│   ├── model.py                    EfficientNet-B3 + categorical / ordinal heads
│   ├── train.py                    full training loop with mixup, AMP, cosine LR, early stop
│   ├── evaluate.py                 QWK, F1, AUC, confusion-matrix plotting
│   └── gradcam.py                  Grad-CAM overlay utilities
├── app.py                          Gradio demonstrator
├── results/                        confusion matrices, preprocessing-grid figure
├── models/                         per-fold checkpoints
└── requirements.txt
```

Dependencies are pinned in `requirements.txt`: PyTorch ≥ 2.2, `timm` ≥ 1.0.7, `albumentations` ≥ 1.4, `grad-cam` ≥ 1.5, `scikit-learn` for metrics, `wandb` for tracking, and `gradio` for the demonstrator.

Code is in Python 3.11+ and follows PEP 8. All modules pass `py_compile`. The preprocessing module has been validated on a synthetic fundus image (centred bright disc on a black background with additive noise) confirming that the output is uint8 `(384, 384, 3)`, that the circle mask zeroes the corners, that the interior contains signal, and that the `cv2.addWeighted` step does not overflow.

A Weights & Biases integration is optional and gracefully no-ops if `WANDB_API_KEY` is unset or if `--no-wandb` is passed.

The Gradio demonstrator (`app.py`) accepts an uploaded fundus image, runs the same Ben Graham preprocessing and validation-time transforms used during training, returns a per-class confidence label widget, and renders the Grad-CAM overlay alongside the prediction. A disclaimer notes that the system is a research demonstrator and not a medical device.

---

## 6. Experimental Protocol

The following protocol will be executed once the APTOS 2019 dataset is downloaded into `data/aptos2019-blindness-detection/`:

1. **Preprocessing audit.** Run `python -m src.visualize_preprocessing --n 5` to produce a five-row figure with one sample per class showing the raw image alongside the Ben Graham output. This is a visual contract check before committing to training time.
2. **Pipeline smoke test.** Run `python -m src.train --smoke-test` to execute the full pipeline (preprocess → augment → forward and backward pass → eval → checkpoint) on roughly 200 stratified training images and two epochs. Any failure caught here costs minutes rather than hours.
3. **Single-fold full schedule, categorical head.** `python -m src.train --folds 0 --epochs 25 --head softmax`. Confirms a healthy validation QWK trajectory and produces the baseline checkpoint used by the Gradio demonstrator.
4. **Single-fold full schedule, ordinal head.** `python -m src.train --folds 0 --epochs 25 --head ordinal` under identical settings otherwise. Yields the paired comparison.
5. **Full 5-fold cross-validation, both heads.** `python -m src.train --folds 0 1 2 3 4 --epochs 25` for each head. Report mean ± standard deviation of QWK, macro F1, and macro AUC across folds, plus per-class F1 averaged across folds, and the pooled confusion matrix.
6. **Qualitative interpretability sweep.** From the validation split of fold 0, sample 10 correctly classified and 10 misclassified images and render Grad-CAM overlays. Inspect for evidence that the model attends to pathology-bearing regions (microaneurysms in mild DR, neovascularisation in proliferative DR) rather than image-acquisition artefacts.

Published APTOS leaderboard solutions, mostly relying on ensembles and additional unlabelled data, reach QWK ≈ 0.93–0.94 on the private test set [8]. A single-fold, single-model EfficientNet-B3 with this recipe is typically expected to land in the QWK 0.88–0.91 band on internal validation; we will report the empirical value once obtained, alongside the caveat that internal validation QWK and competition private-leaderboard QWK are not directly comparable due to test-set composition and labelling differences.

---

## 7. Discussion

### 7.1 Ordinal versus categorical framing

The categorical framing treats DR severity as a five-way classification with no awareness that class 3 is closer to class 4 than to class 0. The ordinal framing encodes the ordering directly into the loss. Under QWK — which penalises far-off-diagonal errors quadratically — one would expect the ordinal head to reduce these costly errors and outperform the categorical head, particularly on the rare extreme classes where the categorical model often has little signal beyond the class weight.

The empirical picture in the published literature is mixed. The strongest APTOS solutions [8] often use a continuous regression head with rounding, which is a coarser ordinal proxy and works well in practice. Direct Frank–Hall ordinal heads sometimes lose to well-tuned softmax baselines, possibly because the cumulative binary targets violate the K − 1 thresholds' implicit monotonicity assumption when the data are noisy. The CORAL formulation [12] addresses this with a hard monotonicity constraint and reports gains on age-estimation benchmarks; replicating that comparison on APTOS under our framework is a natural next step.

This pipeline is set up to answer the question cleanly. The two heads share the backbone, optimization, augmentation, and fold assignment, so the comparison is paired and any difference is attributable to the head choice.

### 7.2 Robustness to inter-device variation

APTOS images come from multiple clinics on different fundus cameras and are noticeably heterogeneous in colour cast, field of view, and focus quality. Production screening systems face an even larger distribution shift between training and deployment sites. Two natural follow-on experiments:

- **Camera-stratified evaluation.** APTOS does not expose camera metadata directly, but a clustering on the colour histogram of the raw images recovers what look like camera-specific clusters [17]. Training on a subset of clusters and evaluating on the held-out ones gives a lower bound on real-world generalization. The expected outcome — substantial QWK drop versus the in-distribution number — motivates either domain-adaptation methods or aggressive colour-normalization in preprocessing.
- **Quality-aware abstention.** A non-trivial fraction of fundus images are out of focus, over-exposed, or partially occluded. The EyeQ corpus [18] provides per-image quality labels (good / usable / reject). Training an explicit quality head on EyeQ and abstaining on images flagged as reject is a practical safety lever for any deployed screening tool, and integrates cleanly with the current pipeline as an auxiliary head on the same backbone.

### 7.3 Federated learning across hospitals

DR screening data is hospital-owned and difficult to centralize for regulatory reasons. Federated learning [19] addresses this by training a shared model from per-site gradient updates without moving raw images. APTOS itself is single-source for these purposes, but combining it with EyePACS [20], Messidor-2 [21], and IDRiD [22] simulates a multi-site federation. Open methodological questions include the effect of severe label-noise heterogeneity between sites on FedAvg convergence and whether site-specific colour-cast harmonization should happen in preprocessing, per-site batch-norm statistics, or a learned domain-adaptation head.

### 7.4 Calibration and uncertainty

For a clinical screening tool, calibration of the predicted probabilities matters as much as top-1 accuracy: a downstream triage system needs to set referral thresholds against a probability that is meaningfully comparable across patients. We do not report calibration metrics in this version of the pipeline. Reliability diagrams and expected calibration error against the temperature-scaled softmax (or the differenced ordinal probabilities, in the ordinal variant) are a straightforward extension.

---

## 8. Limitations

- **APTOS labels are noisy.** Single-grader labels with no adjudication record are a known limitation of this dataset. Reported QWK is bounded above by inter-grader agreement, which is itself in the 0.8–0.9 range for ICDR grading.
- **No external test set.** Internal 5-fold cross-validation gives an in-distribution estimate. Cross-dataset generalization is not assessed in the current protocol but is planned (Section 7.2).
- **Single backbone, single resolution.** EfficientNet-B3 at 384² is a reasonable single-point choice but not exhaustive. Larger backbones, higher input resolutions, and ensembling are routine on APTOS leaderboards and would be expected to add roughly 0.01–0.02 QWK.
- **Grad-CAM caveats.** Attribution maps from Grad-CAM are coarse (12 × 12 at the chosen target layer) and can be sensitive to the choice of target layer. They are useful for sanity-checking but should not be presented to clinicians as a localisation tool.
- **Ordinal head not yet wired into Grad-CAM.** The current Grad-CAM utility supports the categorical head only. An ordinal-head equivalent that attributes against an individual cumulative threshold is straightforward but not yet implemented.
- **Empirical results pending.** This document describes the pipeline and protocol. Quantitative results will be added once the full training runs complete.

---

## 9. Conclusion

We have described a complete, reproducible pipeline for DR severity grading on APTOS 2019. The design follows the published best practices for the problem (Ben Graham preprocessing, EfficientNet, stratified K-fold, mixup, cosine schedule, QWK as the headline metric) and adds a clean, paired comparison between categorical and ordinal output heads. The interpretability layer (Grad-CAM) and the demonstrator (Gradio) round the project out as a self-contained piece of work. Quantitative results from the planned protocol will be added in a follow-up revision.

The interesting questions are not the headline number but the things the comparison surfaces: whether the ordinal framing earns its theoretical advantage in practice, how badly the model breaks under realistic device shift, and whether multi-hospital federation is feasible without sacrificing performance.

---

## References

[1] Yau, J. W. Y., et al. Global prevalence and major risk factors of diabetic retinopathy. *Diabetes Care*, 35(3), 556–564, 2012.

[2] Gulshan, V., et al. Development and validation of a deep learning algorithm for detection of diabetic retinopathy in retinal fundus photographs. *JAMA*, 316(22), 2402–2410, 2016.

[3] Ting, D. S. W., et al. Development and validation of a deep learning system for diabetic retinopathy and related eye diseases. *JAMA*, 318(22), 2211–2223, 2017.

[4] Krause, J., et al. Grader variability and the importance of reference standards for evaluating machine learning models for diabetic retinopathy. *Ophthalmology*, 125(8), 1264–1272, 2018.

[5] Asia Pacific Tele-Ophthalmology Society. APTOS 2019 Blindness Detection. Kaggle competition, 2019. https://www.kaggle.com/c/aptos2019-blindness-detection.

[6] Pratt, H., et al. Convolutional neural networks for diabetic retinopathy. *Procedia Computer Science*, 90, 200–205, 2016.

[7] Graham, B. Kaggle Diabetic Retinopathy Detection competition report (first place). 2015.

[8] Kaggle. APTOS 2019 Blindness Detection final leaderboard and public solution writeups, 2019.

[9] Tan, M., and Le, Q. V. EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 2019.

[10] Frank, E., and Hall, M. A simple approach to ordinal classification. *ECML*, 2001.

[11] Niu, Z., et al. Ordinal regression with multiple output CNN for age estimation. *CVPR*, 2016.

[12] Cao, W., Mirjalili, V., and Raschka, S. Rank consistent ordinal regression for neural networks with application to age estimation. *Pattern Recognition Letters*, 140, 325–331, 2020.

[13] Selvaraju, R. R., et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 2017.

[14] Wightman, R. PyTorch Image Models (timm). https://github.com/huggingface/pytorch-image-models.

[15] Zhang, H., et al. mixup: Beyond empirical risk minimization. *ICLR*, 2018.

[16] Xie, Q., et al. Self-training with Noisy Student improves ImageNet classification. *CVPR*, 2020.

[17] Quellec, G., et al. Automatic detection of rare pathologies in fundus photographs using few-shot learning. *Medical Image Analysis*, 61, 101660, 2020.

[18] Fu, H., et al. Evaluation of retinal image quality assessment networks in different colour spaces. *MICCAI*, 2019.

[19] McMahan, B., et al. Communication-efficient learning of deep networks from decentralized data. *AISTATS*, 2017.

[20] EyePACS. Diabetic Retinopathy Detection. Kaggle competition dataset, 2015.

[21] Decencière, E., et al. Feedback on a publicly distributed image database: the Messidor database. *Image Analysis and Stereology*, 33(3), 231–234, 2014.

[22] Porwal, P., et al. Indian Diabetic Retinopathy Image Dataset (IDRiD): a database for diabetic retinopathy screening research. *Data*, 3(3), 25, 2018.

---

*Source code: F:/Python/dr-detection/. See README.md for setup and run instructions, and requirements.txt for pinned dependencies.*
