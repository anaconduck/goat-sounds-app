# Acoustic-Based Condition Classification of Etawa Goats Using Convolutional Neural Network with MFCC Feature Extraction: A Primary Dataset Study

**Keywords:** Animal Welfare Monitoring, Audio Classification, Deep Learning, MFCC, CNN, Smart Farming, Kambing Etawa

## 🚀 Live Application

The goat condition detection application is available in two platforms:

*   🌐 **Website (Streamlit):** [https://goat-sounds-app29.streamlit.app/](https://goat-sounds-app29.streamlit.app/)
*   📱 **Android (APK):** [Download via Google Drive](https://drive.google.com/drive/folders/1ImxeaMJCgS5a6idDL7ligrUX-iykpOcN?usp=drive_link)

## 🔐 Dataset & Code Access

> [!IMPORTANT]
> **To request access to the dataset:**
>
> Please contact the corresponding author directly via email, providing your institutional affiliation and intended use case. Dataset access is granted for **academic and research purposes only**.
>
> 📧 **Contact:** [wahyukusumaw29@gmail.com](mailto:wahyukusumaw29@gmail.com)
>
> Alternatively, request access via the Google Drive link: 🔗 **[Request Dataset Access](https://drive.google.com/drive/folders/1Gby6n6u0nKs_SCsu1AZ1Vo0HdbJR2Uh?usp=sharing)**

> [!NOTE]
> **To request the complete Google Colab Notebook:**
>
> The full, comprehensive Google Colab notebook (`research_pipeline.ipynb`) containing the entire training and optimization process is available upon request. Please email the author specifying your academic background and purpose.
>
> 📧 **Contact:** [wahyukusumaw29@gmail.com](mailto:wahyukusumaw29@gmail.com)

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Proposed Method](#2-proposed-method)
   - [2.1 Import Library](#21-import-library)
   - [2.2 Load Dataset](#22-load-dataset)
   - [2.3 Split Data](#23-split-data)
   - [2.4 Preprocessing](#24-preprocessing)
   - [2.5 Imbalanced Handling](#25-imbalanced-handling)
   - [2.6 Feature Extraction](#26-feature-extraction)
   - [2.7 Modeling](#27-modeling)
   - [2.8 Evaluation & Deployment](#28-evaluation--deployment)
3. [Results and Discussion](#3-results-and-discussion)
   - [3.1 Experiment 1: Class Imbalance Handling](#31-experiment-1-class-imbalance-handling)
   - [3.2 Experiment 2: MFCC Coefficient Optimization](#32-experiment-2-mfcc-coefficient-optimization)
   - [3.3 Experiment 3: Feature Extraction Comparison](#33-experiment-3-feature-extraction-comparison)
   - [3.4 Experiment 4: Deep Learning Architecture Comparison & 5-Fold Cross-Validation](#34-experiment-4-deep-learning-architecture-comparison--5-fold-cross-validation)
   - [3.5 Overall Summary & Mobile TFLite Deployment](#35-overall-summary--mobile-tflite-deployment)
4. [Conclusion](#4-conclusion)
5. [Reproducibility & Code](#5-reproducibility--code)
6. [Dataset Access](#6-dataset-access)

---

## 1. Introduction

### 1.1 Background and Motivation

Livestock health monitoring is a critical challenge in modern animal husbandry. The Etawa Peranakan (PE) goat (*Capra hircus × Capra aegagrus hircus*) is one of the most economically significant livestock species in Southeast Asia, valued for both milk and meat production. Timely detection of physiological and psychological conditions — such as hunger, normal states, and stress — is essential for maintaining animal welfare and optimizing farm productivity.

Traditional monitoring methods rely on direct human observation, which is labor-intensive, subjective, and impractical at scale. Goats communicate their internal states through vocalizations (bleating), and changes in acoustic patterns — including frequency, amplitude, rhythm, and duration — reliably reflect their physiological conditions [1]. This observation motivates the use of machine listening as a scalable, non-invasive monitoring alternative.

### 1.2 Research Gap

While audio-based animal monitoring has been explored for cattle [2], pigs [3], and poultry [4], studies on goats — particularly using primary datasets, explicit open-set/background rejection (`none`), and systematic deep learning model comparisons — remain scarce. Furthermore, most existing studies either rely on small isolated datasets, employ a single model architecture without cross-validation, or do not evaluate unquantized edge deployment performance for real-world barn recordings.

### 1.3 Contributions

This study makes the following contributions:

1. **Combined Primary Dataset (`N = 2,182`)**: A standardized 2.0-second (`16,000 Hz`, Mono, `PCM_16`) audio dataset combining `Dataset` (`721` clips) and `Dataset_FIX` (`1,461` onset-centered, margin-filtered clips) across four classes: Hungry (`lapar`: `819`), Background / Non-Goat (`none`: `674`), Normal (`normal`: `541`), and Stress (`stress`: `148`).
2. **Systematic Ablation & 5-Fold Cross-Validation**: Four sequential experiments evaluating (i) class imbalance handling, (ii) MFCC coefficient dimensionality, (iii) MFCC vs. Log-Mel Spectrogram representations, and (iv) five deep learning architectures (`CNN Baseline`, `DNN`, `CNN Improved`, unidirectional `LSTM`, and `BiLSTM`) under both `70/15/15` holdout evaluation and Stratified 5-Fold Cross-Validation.
3. **Edge-Ready `float32` TFLite Deployment**: While **CNN Improved** achieves the highest holdout accuracy (**95.43%**, `234,052` parameters), **Class Weight + MFCC 40 Default + CNN Baseline** achieves **94.82%** holdout accuracy and the highest Stratified 5-Fold CV accuracy (**94.09% ± 1.48%**) using only **14,884 parameters** (`66.02 KB` unquantized `float32` `.tflite`, `0.133 ms` mean inference per 2.0-second clip).

---

## 2. Proposed Method

The overall system architecture follows a sequential pipeline to process standardized 2.0-second `.wav` recordings into condition predictions and mobile deployment artifacts. Raw audio conversion and acoustic margin filtering are documented in `Notebooks/convert_wav.ipynb`, while the complete 4-experiment modeling and deployment pipeline is implemented in `Notebooks/research_pipeline.ipynb`.

```text
┌────────────────────────────┐
│      Import Library        │
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│       Load Dataset         │
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│        Split Data          │
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│       Preprocessing        │
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│    Imbalanced Handling     │
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│     Feature Extraction     │
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│          Modeling          │
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│         Evaluation         │
└────────────────────────────┘
```

### 2.1 Import Library

The first step in the implementation initializes the software environment. The codebase imports essential Python libraries for various tasks:
- **`librosa` & `soundfile`**: For loading audio files and extracting acoustic features like MFCCs.
- **`tensorflow.keras`**: For defining, compiling, and training Deep Learning architectures (CNN, DNN, LSTM).
- **`scikit-learn`**: For data splitting, label encoding, class weight calculation, and computing evaluation metrics (Precision, Recall, F1, ROC-AUC).
- **`numpy` & `pandas`**: For array manipulation, mathematical operations, and data aggregation.
- **`matplotlib` & `seaborn`**: For visualizing confusion matrices and training history curves.

### 2.2 Load Dataset

The dataset was collected as **primary data** directly from goat barn environments and standardized into `2.0-second` mono `.wav` clips (`16,000 Hz`, `PCM_16`). In `Notebooks/research_pipeline.ipynb`, pre-cleaned clips from two complementary directories — `Dataset/` (`721` files across three goat vocal classes) and `Dataset_FIX/` (`1,461` files across four classes refined via onset-centered windowing and acoustic margin filtering) — are combined without file duplication.

| Label | Condition | Acoustic & Behavioral Observation |
|-------|-----------|-----------------------------------|
| **`lapar` (Hungry)** | Feed-deprived state | Repetitive bleat bursts throughout the 2.0-second window as goats approach the feed area |
| **`none` (Non-Goat / Background)** | Silence & ambient barn noise | Pure silence or low-amplitude non-tonal barn background without goat vocalizations |
| **`normal` (Normal)** | Resting / content state | Shorter, lower-arousal contact bleats during rumination or calm interaction |
| **`stress` (Stress)** | Psycho-physiological distress | High-intensity harmonic energy extending above 4,000 Hz during isolation or environmental stress |

**Combined Dataset Statistics (`N = 2,182`):**
The class distribution reflects natural occurrence frequencies in operational barn recordings (imbalance ratio `5.53 : 1` between the largest and smallest classes):
- `lapar` (Hungry): **819** samples (**37.53%**)
- `none` (Background / Non-Goat): **674** samples (**30.89%**)
- `normal` (Normal): **541** samples (**24.79%**)
- `stress` (Stress): **148** samples (**6.78%**)

### 2.3 Split Data

To prevent data leakage, the `2,182` samples are partitioned into three mutually exclusive subsets using stratified splitting (`SEED = 42`), preserving class proportions across every subset:

| Subset | Ratio | Count | Class Breakdown (`lapar` / `none` / `normal` / `stress`) | Purpose |
|--------|-------|-------|----------------------------------------------------------|---------|
| Training | 70% | 1,527 samples | 573 / 472 / 379 / 103 | Model parameter updates (and waveform augmentation in Exp 1 Scenarios 3–4). |
| Validation | 15% | 327 samples | 123 / 101 / 81 / 22 | Monitored by `EarlyStopping` and `ReduceLROnPlateau`. |
| Test | 15% | 328 samples | 123 / 101 / 81 / 23 | Held-out evaluation for Experiments 1–4 and TFLite verification. |

In addition to the `70/15/15` holdout split, Experiment 4 conducts **Stratified 5-Fold Cross-Validation** across all `2,182` samples to measure out-of-fold generalization stability across architectures.

### 2.4 Preprocessing

Raw field recordings (`.m4a`, `.mp3`, `.wav`, `.aac`, `.ogg`) in `First-Raw/` are converted into `Dataset_FIX/` via `Notebooks/convert_wav.ipynb` prior to running `Notebooks/research_pipeline.ipynb`:

```text
[Raw Barn Recording]
  (First-Raw/{lapar, normal, stress})
       │
       ▼
[FFmpeg Decoding]
  (Mono, 16,000 Hz, 16-bit PCM)
       │
       ▼
[Onset-Centered Windowing]
  (2.0-second window starting 0.35s before local RMS energy peaks)
       │
       ▼
[Dead-Zone Margin Filtering]
  (RMS + Relative RMS + Active Ratio + ZCR + Centroid + Flatness + Vocal Band 250–3800 Hz + Core Ratio)
       │
       ├── Pure Goat Vocalization ──► Dataset_FIX/{lapar, normal, stress}/{class} {n}.wav
       ├── Pure Silence / Ambient ──► Dataset_FIX/none/none {n}.wav
       └── Ambiguous Gray-Zone   ──► Discarded
```

Because `Dataset/` and `Dataset_FIX/` already contain verified 2.0-second `.wav` files (`32,000` samples at `16,000 Hz`), `Notebooks/research_pipeline.ipynb` loads the waveforms directly without re-running raw audio conversion.

### 2.5 Imbalanced Handling

Four training-set strategies are evaluated in Experiment 1 (`augmentation` is applied strictly to the `1,527` training waveforms):

1. **Scenario 1 — Raw (No Class Weight)**: Direct training on the original imbalanced training distribution (`1,527` samples).
2. **Scenario 2 — Class Weight (Control Strategy)**: Balanced loss weighting inversely proportional to class frequency (`lapar: 0.666`, `none: 0.809`, `normal: 1.007`, `stress: 3.706`):
   ```text
   Weight = Total_Train_Samples / (Num_Classes × Class_Train_Samples)
   ```
3. **Scenario 3 — Balance Augmentation (`573` samples/class)**: Waveform augmentation (Gaussian noise, random time shift, pitch shift, and time stretch) equalizing minority classes to the majority class count (`2,292` total training samples).
4. **Scenario 4 — Oversampling Augmentation (`700` samples/class)**: Augmenting every class up to `700` samples (`2,800` total training samples).

### 2.6 Feature Extraction

Each 2.0-second clip (`32,000` samples) is framed with `N_FFT = 512` (`32 ms`) and `HOP_LENGTH = 256` (`16 ms`), producing `125` temporal frames:

```text
[Audio Signal] (32,000 samples @ 16,000 Hz)
       │
       ▼
[Framing & STFT] (N_FFT = 512, Hop = 256 → 125 frames)
       │
       ▼
[Mel Filter Bank & Log Power] (128 Mel bands → Log-Mel Spectrogram: 125 × 128)
       │
       ▼
[Discrete Cosine Transform (DCT)]
       ├── MFCC 13          (125 × 13)
       ├── MFCC 20          (125 × 20)
       ├── MFCC 40 Default  (125 × 40)
       └── MFCC 40 Improved (125 × 120: Static + Δ + ΔΔ, cepstral liftering)
```

### 2.7 Modeling

Five neural network architectures are evaluated in `Notebooks/research_pipeline.ipynb`:

1. **CNN Baseline (`14,884` parameters on `125 × 40`)**: Two `Conv1D` blocks (`32` and `64` filters, `kernel_size=3`, `BatchNormalization`, `MaxPooling1D`), `GlobalAveragePooling1D`, `Dense(64)` with `Dropout(0.3)`, and `Dense(4, softmax)`.
2. **DNN (`2,736,836` parameters)**: Flattens `(125, 40)` into `5,000` inputs followed by dense layers (`512`, `256`, `128`) with `BatchNormalization` and `Dropout`.
3. **CNN Improved (`234,052` parameters)**: Three multi-layer `Conv1D` blocks (`64`, `128`, `128` filters) with L2 regularization (`1e-4`), `BatchNormalization`, `SpatialDropout1D`, `GlobalAveragePooling1D`, and `Dense(128)`.
4. **LSTM (`42,052` parameters)**: Two stacked unidirectional `LSTM` layers (`64` and `32` units, L2 `1e-4`, `BatchNormalization`, `Dropout(0.3)`) followed by `Dense(64)`.
5. **BiLSTM (`100,164` parameters)**: Two stacked bidirectional `LSTM` layers (`64` and `32` units per direction, L2 `1e-4`, `BatchNormalization`, `Dropout(0.3)`) followed by `Dense(64)`.

**Training Configuration:**
- **Optimizer:** Adam (`learning_rate = 1e-3`, `1e-4` for DNN)
- **Loss Function:** Categorical Cross-Entropy
- **Batch Size / Max Epochs:** `32` / `150` epochs
- **Callbacks:** `EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)` and `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6)`. Both early-stopped runtime and full 150-epoch runtime are recorded for every configuration.

### 2.8 Evaluation & Deployment

Models are evaluated using **Accuracy**, weighted **Precision**, weighted **Recall**, **Weighted F1**, **Macro F1** (in 5-Fold CV), and multi-class **ROC-AUC** (`ovr`). The selected deployment architecture is exported directly to **unquantized (`float32`) TensorFlow Lite** (`Results/Model_Research_Gabungan/best_model_4kelas.tflite`) and tested on both the held-out test set (`N = 328`) and continuous multi-second audio streams via an automatic 2.0-second window selector.

---

## 3. Results and Discussion

### 3.1 Experiment 1: Class Imbalance Handling

**Objective:** Evaluate four class-imbalance strategies on the 4-class combined dataset (`lapar`: 37.53%, `none`: 30.89%, `normal`: 24.79%, `stress`: 6.78%).

**Controlled variables:** `CNN Baseline` architecture; `MFCC 40` features (`N_test = 328`).

| Variant | Accuracy | Precision | Recall | Weighted F1 | ROC-AUC | Best Epoch | Stop Epoch | Early Stop (s) | Full 150 Ep (s) |
|---------|----------|-----------|--------|-------------|---------|------------|------------|----------------|-----------------|
| 1. Raw (No Class Weight) | 0.9421 | 0.9464 | 0.9421 | 0.9422 | 0.9946 | 5 | 25/150 | 12.56 | 64.59 |
| **2. Class Weight (Control)** | **0.9329** | **0.9341** | **0.9329** | **0.9331** | **0.9931** | **16** | **36/150** | **18.80** | **67.77** |
| 3. Balance Augmentation (573/class) | 0.9360 | 0.9359 | 0.9360 | 0.9359 | **0.9951** | 7 | 27/150 | 17.72 | 94.29 |
| **4. Augment 700/class** | **0.9451** | **0.9451** | **0.9451** | **0.9451** | 0.9947 | 8 | 28/150 | 21.81 | 111.26 |

**Analysis:** All four scenarios yield test accuracy within `93.29%–94.51%`. Oversampling to `700` samples per class (`2,800` training clips) reaches the highest holdout accuracy and Weighted F1 (`94.51%`, `F1 stress = 1.00`), at `1.64×` the 150-epoch training time of unaugmented training. Applying **Class Weight** (`3.706×` penalty on `stress`) increases `stress` precision from `0.88` (Raw) to `0.96` (`F1 = 0.98`) without adding synthetic waveforms. To keep Experiments 2–4 strictly grounded in authentic recorded signals without synthetic augmentation variance, **Class Weight** on the original training set is used as the controlled baseline strategy.

---

### 3.2 Experiment 2: MFCC Coefficient Optimization

**Objective:** Determine the MFCC dimensionality that maximizes 4-class discrimination and training efficiency.

**Controlled variables:** `CNN Baseline` architecture; `Class Weight` strategy (`N_test = 328`).

| Variant | Input Shape | Parameters | Accuracy | Precision | Recall | Weighted F1 | ROC-AUC | Best Epoch | Stop Epoch | Early Stop (s) | Full 150 Ep (s) |
|---------|-------------|------------|----------|-----------|--------|-------------|---------|------------|------------|----------------|-----------------|
| MFCC 13 | 125 × 13 | 12,292 | 0.9268 | 0.9307 | 0.9268 | 0.9273 | 0.9883 | 11 | 31/150 | 17.89 | 67.78 |
| MFCC 20 | 125 × 20 | 12,964 | 0.9299 | 0.9312 | 0.9299 | 0.9299 | 0.9923 | 8 | 28/150 | 14.77 | 62.01 |
| **MFCC 40 Default** | **125 × 40** | **14,884** | **0.9482** | **0.9518** | **0.9482** | **0.9484** | **0.9945** | **10** | **30/150** | **11.59** | **50.74** |
| MFCC 40 Improved (Static + Δ + ΔΔ) | 125 × 120 | 22,564 | 0.9329 | 0.9373 | 0.9329 | 0.9335 | 0.9927 | 7 | 27/150 | 19.64 | 80.48 |

**Analysis:** **MFCC 40 Default** achieves the highest accuracy (`94.82%`), Weighted F1 (`0.9484`), and ROC-AUC (`0.9945`), while also converging fastest (`11.59 s` early stop; `50.74 s` for 150 epochs). Lower-order representations (`MFCC 13` and `MFCC 20`) lose fine upper-harmonic separation between `lapar`, `normal`, and `stress`, whereas appending first- and second-order delta channels (`MFCC 40 Improved`, `120` channels) increases parameter count to `22,564` and reduces test accuracy by `1.53` percentage points.

---

### 3.3 Experiment 3: Feature Extraction Comparison

**Objective:** Compare decorrelated cepstral features (`MFCC 40 Default`) against full-band `Log-Mel Spectrogram` (`128` Mel bands).

**Controlled variables:** `CNN Baseline` architecture; `Class Weight` strategy (`N_test = 328`).

| Variant | Representation | Input Shape | Parameters | Accuracy | Precision | Recall | Weighted F1 | ROC-AUC | Best Epoch | Stop Epoch | Early Stop (s) | Full 150 Ep (s) |
|---------|----------------|-------------|------------|----------|-----------|--------|-------------|---------|------------|------------|----------------|-----------------|
| **MFCC 40 Default** | Cepstral | **125 × 40** | **14,884** | **0.9482** | **0.9518** | **0.9482** | **0.9484** | **0.9945** | **10** | **30/150** | **11.59** | **50.74** |
| Log-Mel Spectrogram | Spectral | 125 × 128 | 23,332 | 0.9360 | 0.9391 | 0.9360 | 0.9360 | 0.9941 | 62 | 82/150 | 40.52 | 74.39 |

**Analysis:** **MFCC 40 Default** outperforms `Log-Mel Spectrogram` by `+1.22` percentage points (`94.82%` vs. `93.60%`) while using `36.2%` fewer parameters (`14,884` vs. `23,332`). In addition, `MFCC 40 Default` reaches its optimal validation loss at epoch `10` (`11.59 s`), whereas `Log-Mel Spectrogram` requires `62` epochs (`40.52 s` early stop). Accordingly, `MFCC 40 Default` is carried forward to Experiment 4.

---

### 3.4 Experiment 4: Deep Learning Architecture Comparison & 5-Fold Cross-Validation

**Objective:** Compare five neural network architectures (`CNN Baseline`, `DNN`, `CNN Improved`, unidirectional `LSTM`, and `BiLSTM`) on `MFCC 40 Default` (`125 × 40`) with `Class Weight` under both the `70/15/15` holdout split and Stratified 5-Fold Cross-Validation.

#### 3.4.1 Holdout Evaluation (`N_test = 328`)

| Architecture | Structure | Parameters | Accuracy | Precision | Recall | Weighted F1 | ROC-AUC | Best Epoch | Stop Epoch | Early Stop (s) | Full 150 Ep (s) |
|--------------|-----------|------------|----------|-----------|--------|-------------|---------|------------|------------|----------------|-----------------|
| **CNN Baseline** | 2-block Conv1D + BN | **14,884** | 0.9482 | 0.9518 | 0.9482 | 0.9484 | 0.9945 | 10 | 30/150 | **11.59** | **50.74** |
| DNN | 3-layer Dense + BN | 2,736,836 | 0.9055 | 0.9061 | 0.9055 | 0.9057 | 0.9854 | 6 | 26/150 | 43.40 | 222.41 |
| **CNN Improved** | 3-block Conv1D + SpatialDropout | 234,052 | **0.9543** | **0.9545** | **0.9543** | **0.9543** | **0.9956** | 13 | 33/150 | 41.76 | 175.68 |
| LSTM | 2-layer Unidirectional LSTM | 42,052 | 0.8506 | 0.8570 | 0.8506 | 0.8518 | 0.9693 | 6 | 26/150 | 84.57 | 508.82 |
| BiLSTM | 2-layer Bidirectional LSTM | 100,164 | 0.9177 | 0.9180 | 0.9177 | 0.9178 | 0.9884 | 16 | 36/150 | 148.20 | 620.94 |

#### 3.4.2 Stratified 5-Fold Cross-Validation (`N = 2,182`)

| Architecture | Parameters | Accuracy (Mean ± Std) | Weighted F1 (Mean ± Std) | Macro F1 (Mean ± Std) | ROC-AUC (Mean ± Std) | OOF `none` Recall | OOF `stress` Recall | Total 5-Fold Time (s) |
|--------------|------------|-----------------------|--------------------------|-----------------------|----------------------|-------------------|---------------------|-----------------------|
| **CNN Baseline** | **14,884** | **0.9409 ± 0.0148** | **0.9408 ± 0.0149** | **0.9416 ± 0.0217** | **0.9918 ± 0.0022** | **100.00%** (674/674) | 93.92% (139/148) | **89.83** |
| DNN | 2,736,836 | 0.9129 ± 0.0170 | 0.9131 ± 0.0169 | 0.9103 ± 0.0173 | 0.9817 ± 0.0071 | 100.00% (674/674) | 88.51% (131/148) | 217.33 |
| **CNN Improved** | 234,052 | 0.9400 ± 0.0111 | 0.9400 ± 0.0110 | 0.9399 ± 0.0164 | 0.9915 ± 0.0029 | 100.00% (674/674) | **95.27%** (141/148) | 212.78 |
| LSTM | 42,052 | 0.9056 ± 0.0189 | 0.9055 ± 0.0185 | 0.9013 ± 0.0246 | 0.9810 ± 0.0031 | 99.85% | 91.22% | 718.28 |
| BiLSTM | 100,164 | 0.9193 ± 0.0143 | 0.9194 ± 0.0145 | 0.9164 ± 0.0186 | 0.9858 ± 0.0046 | 99.85% (673/674) | 91.22% (135/148) | 901.05 |

**Discussion:**
- **1D Convolutional Models (`CNN Baseline` & `CNN Improved`)**: On the holdout test set, `CNN Improved` reaches the highest accuracy (`95.43%`), followed closely by `CNN Baseline` (`94.82%`). Across Stratified 5-Fold Cross-Validation (`N = 2,182`), both models perform above `94%`, with `CNN Baseline` achieving the highest mean accuracy (`94.09% ± 1.48%`) and `Macro F1` (`0.9416`), while `CNN Improved` exhibits the lowest fold-to-fold standard deviation (`± 1.11%`) and highest out-of-fold `stress` recall (`95.27%`). Both achieve **100.00% (`674/674`) recall on `none`**, preventing false alarms on barn background audio.
- **Recurrent Models (`LSTM` vs. `BiLSTM`)**: Bidirectional context improves holdout accuracy from `85.06%` (`LSTM`) to `91.77%` (`BiLSTM`) and 5-fold mean accuracy from `90.56%` to `91.93%`, at the cost of long sequential training times (`718.28 s` and `901.05 s` across 5 folds — `8–10×` slower than `CNN Baseline`). On fixed 2.0-second (`125`-frame) clips, local temporal-cepstral convolutions capture bleat harmonics more effectively than sequential gate recurrence.
- **Dense Network (`DNN`)**: Flattening `(125, 40)` inflates parameter count to `2.74M` while discarding local frame adjacency, limiting 5-fold accuracy to `91.29%`.

---

### 3.5 Overall Summary & Mobile TFLite Deployment

#### 3.5.1 Complete Holdout Experiment Results (`15` Configurations)

| Experiment | Variant | Accuracy | Precision | Recall | Weighted F1 | ROC-AUC | Best Epoch | Stop Epoch | Early Stop (s) | Full 150 Ep (s) |
|------------|---------|----------|-----------|--------|-------------|---------|------------|------------|----------------|-----------------|
| Eks 1: Imbalance | 1. Raw (No CW) | 0.9421 | 0.9464 | 0.9421 | 0.9422 | 0.9946 | 5 | 25/150 | 12.56 | 64.59 |
| Eks 1: Imbalance | 2. Class Weight | 0.9329 | 0.9341 | 0.9329 | 0.9331 | 0.9931 | 16 | 36/150 | 18.80 | 67.77 |
| Eks 1: Imbalance | 3. Balance Aug. | 0.9360 | 0.9359 | 0.9360 | 0.9359 | 0.9951 | 7 | 27/150 | 17.72 | 94.29 |
| Eks 1: Imbalance | 4. Aug 700/class | 0.9451 | 0.9451 | 0.9451 | 0.9451 | 0.9947 | 8 | 28/150 | 21.81 | 111.26 |
| Eks 2: MFCC Optim. | MFCC 13 | 0.9268 | 0.9307 | 0.9268 | 0.9273 | 0.9883 | 11 | 31/150 | 17.89 | 67.78 |
| Eks 2: MFCC Optim. | MFCC 20 | 0.9299 | 0.9312 | 0.9299 | 0.9299 | 0.9923 | 8 | 28/150 | 14.77 | 62.01 |
| Eks 2: MFCC Optim. | **MFCC 40 Default** | **0.9482** | **0.9518** | **0.9482** | **0.9484** | **0.9945** | **10** | **30/150** | **11.59** | **50.74** |
| Eks 2: MFCC Optim. | MFCC 40 Improved | 0.9329 | 0.9373 | 0.9329 | 0.9335 | 0.9927 | 7 | 27/150 | 19.64 | 80.48 |
| Eks 3: Feature Extr. | **MFCC 40 Default** | **0.9482** | **0.9518** | **0.9482** | **0.9484** | **0.9945** | **10** | **30/150** | **11.59** | **50.74** |
| Eks 3: Feature Extr. | Log-Mel Spectrogram | 0.9360 | 0.9391 | 0.9360 | 0.9360 | 0.9941 | 62 | 82/150 | 40.52 | 74.39 |
| Eks 4: Model DL | **CNN Baseline (Deployed)** | **0.9482** | **0.9518** | **0.9482** | **0.9484** | **0.9945** | **10** | **30/150** | **11.59** | **50.74** |
| Eks 4: Model DL | DNN | 0.9055 | 0.9061 | 0.9055 | 0.9057 | 0.9854 | 6 | 26/150 | 43.40 | 222.41 |
| Eks 4: Model DL | **CNN Improved (Best Holdout)** | **0.9543** | **0.9545** | **0.9543** | **0.9543** | **0.9956** | **13** | **33/150** | **41.76** | **175.68** |
| Eks 4: Model DL | LSTM | 0.8506 | 0.8570 | 0.8506 | 0.8518 | 0.9693 | 6 | 26/150 | 84.57 | 508.82 |
| Eks 4: Model DL | BiLSTM | 0.9177 | 0.9180 | 0.9177 | 0.9178 | 0.9884 | 16 | 36/150 | 148.20 | 620.94 |

#### 3.5.2 Selected Mobile Deployment Configuration (`float32`, Unquantized)

> [!IMPORTANT]
> **Deployed Configuration: `Class Weight + MFCC 40 Default + CNN Baseline` (`best_model_4kelas.tflite`)**
>
> | Metric / Specification | Value |
> |------------------------|-------|
> | Input / Output Tensor Shape | `[1, 125, 40]` (`float32`) → `[1, 4]` (`lapar`, `none`, `normal`, `stress`) |
> | Parameter Count | **14,884** (`15.7×` smaller than `CNN Improved`) |
> | Holdout Accuracy / Weighted F1 / ROC-AUC | **94.82%** / **0.9484** / **0.9945** |
> | 5-Fold CV Accuracy / Weighted F1 / Macro F1 | **94.09% ± 1.48%** / **0.9408 ± 0.0149** / **0.9416 ± 0.0217** |
> | TFLite File Size (`float32`, No Quantization) | **66.02 KB** (`67,600` bytes) |
> | Keras vs. TFLite Prediction Agreement (`N = 328`) | **100.00%** (max probability difference `3.58 × 10⁻⁷`) |
> | Mean TFLite Inference Latency | **0.133 ms** per 2.0-second clip |
> | Long-Audio 2.0s Window Auto-Selection Test | **4 / 4 scenarios correct** (`stress`, `lapar`, `normal`, and pure `none` stream) |

---

## 4. Conclusion

1. **Dataset Consolidation (`N = 2,182`)**: Combining verified 2.0-second `.wav` segments from `Dataset` (`721`) and `Dataset_FIX` (`1,461`) provides a balanced 4-class benchmark (`lapar`: `819`, `none`: `674`, `normal`: `541`, `stress`: `148`) capable of both condition classification and background noise rejection.
2. **Feature Representation**: `MFCC 40 Default` (`125 × 40`, without delta expansion) consistently outperforms `MFCC 13`, `MFCC 20`, `MFCC 40 Improved` (`120` channels), and `Log-Mel Spectrogram` (`125 × 128`) in both accuracy (`94.82%`) and convergence speed (`11.59 s`).
3. **Architecture Generalization**: `CNN Improved` achieves the top holdout accuracy (`95.43%`), while `CNN Baseline` leads Stratified 5-Fold Cross-Validation (`94.09% ± 1.48%`, `OOF Recall none = 100.00%`) at a fraction of the parameter budget (`14,884` vs. `234,052`), outperforming `BiLSTM` (`91.93%`), `DNN` (`91.29%`), and unidirectional `LSTM` (`90.56%`).
4. **Direct `float32` Mobile Readiness**: Because `CNN Baseline` requires only `14,884` parameters, exporting directly to full-precision `float32` TensorFlow Lite without post-training quantization yields a **66.02 KB** model (`0.133 ms` inference time) with zero quantization accuracy loss (`100.00%` match with Keras).

### CNN Baseline Architecture Details (`14,884` Parameters)
1. **Input Layer**: Receives unscaled `MFCC 40 Default` matrix of shape `(125, 40)`.
2. **First Convolutional Block**: `Conv1D(32, kernel_size=3, padding='same', activation='relu')` → `BatchNormalization()` → `MaxPooling1D(pool_size=2)`.
3. **Second Convolutional Block**: `Conv1D(64, kernel_size=3, padding='same', activation='relu')` → `BatchNormalization()` → `MaxPooling1D(pool_size=2)`.
4. **Temporal Aggregation**: `GlobalAveragePooling1D()` producing a 64-dimensional representation.
5. **Classifier Head**: `Dense(64, activation='relu')` → `Dropout(0.3)` → `Dense(4, activation='softmax')` outputting probabilities for `lapar`, `none`, `normal`, and `stress`.

---

## 5. Reproducibility & Code

### 5.1 Project Structure

```text
Kambing/
├── Dataset/                             ← Original 3-class audio clips (721 .wav files, 2.0s)
│   ├── lapar/                           ← 247 samples
│   ├── normal/                          ← 377 samples
│   └── stress/                          ← 97 samples
│
├── Dataset_FIX/                         ← Margin-filtered 4-class clips (1,461 .wav files, 2.0s)
│   ├── lapar/                           ← 572 samples
│   ├── none/                            ← 674 samples
│   ├── normal/                          ← 164 samples
│   └── stress/                          ← 51 samples
│
├── First-Raw/                           ← Raw field recordings (.m4a / .mp3 / .wav)
│   ├── lapar/
│   ├── normal/
│   └── stress/
│
├── Notebooks/
│   ├── convert_wav.ipynb                ← Onset-centered & dead-zone margin WAV conversion
│   ├── tahap3_none.ipynb                ← Stage-3 Dataset_FIX purification & 4-class experiments
│   └── research_pipeline.ipynb          ← Combined Dataset + Dataset_FIX (N=2,182) & FP32 TFLite pipeline
│
├── Results/                             ← Generated figures, CSV summaries, and exported models
│   ├── research_exp1_results.csv
│   ├── research_exp2_results.csv
│   ├── research_exp3_results.csv
│   ├── research_exp4_holdout_results.csv
│   ├── research_exp4_5fold_summary.csv
│   ├── research_ringkasan_seluruh_eksperimen.csv
│   └── Model_Research_Gabungan/
│       ├── best_model_4kelas.keras
│       ├── best_model_4kelas.tflite     ← 66.02 KB unquantized float32 TFLite model
│       ├── cnn_baseline_4kelas.keras
│       ├── cnn_baseline_4kelas.tflite
│       ├── labels.txt
│       └── model_config.json
│
├── app.py                               ← Streamlit inference application
└── requirements.txt                     ← Python dependencies
```

### 5.2 Requirements

- Python ≥ 3.10
- See `requirements.txt` for full dependency list

Key libraries:

| Library | Purpose |
|---------|---------|
| `librosa`, `soundfile` | Audio loading, STFT, MFCC & Log-Mel feature extraction |
| `imageio-ffmpeg` | Raw audio decoding to standardized `16 kHz` `PCM_16` `.wav` |
| `tensorflow / keras` | Deep learning training & `float32` TFLite conversion |
| `scikit-learn` | Stratified splitting, 5-Fold CV, class weights, evaluation metrics |
| `numpy`, `pandas` | Numerical computation, tabular experiment summaries |
| `streamlit` | Web inference interface |

### 5.3 Running the Experiments

**Step 1 — Clone the repository:**
```bash
git clone https://github.com/username/Kambing.git
cd Kambing
```

**Step 2 — Create virtual environment:**
```bash
# Windows
python -m venv .venv && .venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv && source .venv/bin/activate
```

**Step 3 — Install dependencies:**
```bash
pip install --upgrade pip && pip install -r requirements.txt
```

**Step 4 — Optional raw audio conversion** *(only if re-generating `Dataset_FIX/` from `First-Raw/`)*:

Open `Notebooks/convert_wav.ipynb` to review or run the onset-centered & margin-filtering WAV conversion.

**Step 5 — Run the combined research pipeline:**

Open and run all cells in `Notebooks/research_pipeline.ipynb`. All 4 experiments, Stratified 5-Fold Cross-Validation (`CNN Baseline`, `DNN`, `CNN Improved`, `LSTM`, `BiLSTM`), and `float32` TFLite export execute sequentially and save outputs to `Results/` and `Results/Model_Research_Gabungan/`.

**Step 6 — Launch inference application:**
```bash
streamlit run app.py
```
Navigate to `http://localhost:8501` to upload goat audio files and receive real-time condition predictions.

---

## 6. Dataset Access

The audio dataset is **not included** in this repository due to file size constraints. The dataset constitutes primary research data collected under a formal research protocol.



### Dataset Terms of Use

- Academic use only
- Proper attribution required in any publication using this dataset
- Commercial use strictly prohibited without written permission
- Redistribution without consent is not permitted

---

*All experiments are fully reproducible with `SEED = 42` applied to Python `random`, NumPy, and TensorFlow random number generators.*
