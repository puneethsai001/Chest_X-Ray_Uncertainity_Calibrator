# Chest X-Ray Uncertainty Calibrator

Code for the project **"Evaluating Uncertainty Calibration Under Chest X-Ray Image Corruption for Pneumonia Detection"**.

We train a pneumonia classifier on **clean** PneumoniaMNIST images only. Then we test how trustworthy its confidence is when the X-rays are corrupted, using MedMNIST-C. We compare plain softmax, three temperature-scaling strategies and MC dropout.

This README maps each file to the part of the proposal it implements, so it can be used as a reference while writing the report.

---

## Scope: what changed from the proposal

| Proposal item | Status |
|---|---|
| **H2**: temperature scaling fit on clean val gives little ECE improvement under corruption | ✅ in scope |
| **H3**: temperature scaling fit on mild seen corruptions helps on severe seen types, but less on unseen types | ✅ in scope |
| **MC dropout** (30 passes, only the head dropout active) | ✅ in scope, as an extra method compared on the same calibration metrics |
| H1: softmax gets more overconfident as corruption increases | ❌ dropped |
| H4: MC dropout shifts accuracy–coverage curves | ❌ dropped, and accuracy–coverage curves were not produced |
| Inception v3 as a candidate backbone | ❌ not trained. Only ResNet-18, MobileNet V2 and AlexNet were compared |

Mention these changes in the report, for example in Limitations.

**Correction to the proposal:** PneumoniaMNIST has **4,708** training images, not 470.

---

## Pipeline at a glance

```
data_load.ipynb ──► splits/ (half A / half B, seen / unseen types)
       │
train_model.ipynb ──► models/mobilenet_v2_seed{0-4}.pt
       │
get_predictions.ipynb ──► outputs/preds/mobilenet_v2_seed{0-4}.npz   (logits + MC dropout outputs)
       │
calibration.ipynb ──► outputs/results/*.csv + outputs/figures/*  (temperatures, metrics, bootstrap CIs, figures)
       ▲
src/calibration.py (temperature fitting + metrics)
```

Run the notebooks in this order. Each one reads what the previous one saved.

---

## Files

### `src/data.py`: shared data code
- **Proposal:** Section 2, preprocessing: *"Grayscale images are copied across three channels, resized … and normalized per each model's pretrained specifications."*
- `get_transform(img_size, train)`: grayscale → 3 channels, ImageNet mean/std normalization. Images are already 224×224. The 299 resize was meant for Inception v3, which was not used.
  - `train=True` adds light augmentation: horizontal flip and rotation up to 10°. It is used **only** for training.
- `CORRUPTED_DIR`: where the MedMNIST-C `.npz` files live. The default is `data/medmnist_c/`; override it with the `MEDMNISTC_DIR` environment variable.

### `notebooks/data_load.ipynb`: data, checks and splits
- **Proposal:** Section 2, the dataset sizes and the half A / half B and seen/unseen design.
- Loads clean PneumoniaMNIST at 224×224:

  | Split | Images | Normal | Pneumonia |
  |---|---|---|---|
  | Train | 4,708 | 1,214 | 3,494 (74.2%) |
  | Val | 524 | 135 | 389 (74.2%) |
  | Test | 624 | 234 | 390 (62.5%) |

- Loads MedMNIST-C: **13 corruption types × 5 severities** of the 624 test X-rays. Each file holds 3,120 images stored in severity blocks, so X-ray `i` at severity `s` is at index `(s-1)*624 + i`. This layout is checked for all 13 files.
- **Half A / half B split** (§9): a stratified split of the 624 test X-ray ids into two halves of 312 (117 normal + 195 pneumonia each, seed 42).
  - The split is **by X-ray**, so every corrupted version of an X-ray stays in the same half.
  - **Half A** is used to fit temperatures. **Half B** is used only for evaluation.
  - Saved to `splits/half_A_idx.npy` and `splits/half_B_idx.npy`.
- **Seen / unseen corruption types** (§10), fixed in advance and saved to `splits/seen_unseen.json`:
  - **Seen (8), allowed for fitting:** brightness_down, brightness_up, contrast_down, contrast_up, gamma_corr_down, gamma_corr_up, jpeg_compression, pixelate
  - **Unseen (5), never used for fitting:** gaussian_blur, gaussian_noise, shot_noise, speckle_noise, impulse_noise

### `notebooks/train_model.ipynb`: backbone selection and the 5 final models
- **Proposal:** Section 2: *"Four pretrained neural networks are considered … the one with the highest clean validation accuracy is selected … trained on clean images only, using five random seeds and a dropout layer immediately before the classifier."*
- **Same recipe for every backbone:**
  - ImageNet-pretrained, with a new head `Dropout(p=0.3) → Linear(features, 2)`
  - Adam, lr 1e-4, batch size 32, 15 epochs
  - Plain cross-entropy with no class weighting, because weighting would distort the probabilities
  - Light augmentation
  - After each epoch the model is evaluated on clean val, and the weights from the epoch with the **lowest val loss** are kept
- **§4–6:** ResNet-18, MobileNet V2 and AlexNet, each trained with seed 0. Each one has build (a), train (b) and evaluate (c) steps.
- **§7, backbone selection:** highest val accuracy wins, and a tie goes to the lowest val loss (NLL). Saved to `outputs/backbone_selection.csv`.

  | Backbone | Val acc | Val AUC | Val NLL | Best epoch |
  |---|---|---|---|---|
  | **MobileNet V2** ✅ | 0.9905 | 0.9997 | **0.0235** | 12 |
  | ResNet-18 | 0.9905 | 0.9996 | 0.0261 | 7 |
  | AlexNet | 0.9847 | 0.9990 | 0.0385 | 5 |

  MobileNet V2 and ResNet-18 tie on accuracy, and MobileNet V2 wins on lower NLL. The margin is small and comes from a single seed, so note this in the report.
- **§8:** MobileNet V2 trained with 4 more seeds (1–4). If a seed's checkpoint already exists, training is skipped.

  | Seed | Val acc | Val AUC | Val NLL | Best epoch |
  |---|---|---|---|---|
  | 0 | 0.9905 | 0.9997 | 0.0235 | 12 |
  | 1 | 0.9943 | 0.9998 | 0.0170 | 13 |
  | 2 | 0.9905 | 0.9996 | 0.0227 | 13 |
  | 3 | 0.9943 | 0.9999 | 0.0174 | 15 |
  | 4 | 0.9924 | 0.9994 | 0.0240 | 13 |

  **Val accuracy across seeds: 0.9924 ± 0.0019.**
- **§9:** the 5 final models are copied to `models/mobilenet_v2_seed{0-4}.pt`. Each file holds the weights, the seed, the best epoch, the val metrics and the training history.
- **§10, MC dropout check:**
  - In eval mode, outputs are identical on every run.
  - Turning on only the head dropout (`classifier.0`) makes outputs vary.
  - The models are very confident: the std over 30 passes is close to 0 for most val images.

### `notebooks/get_predictions.ipynb`: run the models once and save the outputs
- **Proposal:** Section 2: *"MedMNIST-C provides corrupted test images at five severity levels, which are used only for calibration and evaluation"* and *"probabilities are averaged over 30 stochastic passes, with only the head-dropout layer active while all other layers, including batch norm, stay in evaluation mode."*
- Runs the 5 final models on:
  - clean val (524 images)
  - clean test (624)
  - all corrupted test images (13 × 5 × 624 = 40,560)

  No training images are used.
- For every image it saves:
  - **logits** with dropout off, used for softmax and temperature scaling
  - **MC dropout** p(pneumonia), averaged over **30 passes** with only the head dropout active and everything else in eval mode. The dropout masks are seeded, so results are reproducible.
- **MC dropout shortcut:** only the head dropout is random, so the backbone runs once per image and the 30 dropout passes are applied to its 1,280 features. §5 checks that this gives the same logits as the full model (difference ≈ 5e-6).
- The notebook does not split half A and half B. That happens in the calibration notebook.
- **Output:** `outputs/preds/mobilenet_v2_seed{s}.npz`

  | Key | Shape | Contents |
  |---|---|---|
  | `val_logits`, `val_mc`, `val_labels` | (524, 2), (524,), (524,) | clean val |
  | `test_logits`, `test_mc`, `test_labels` | (624, 2), (624,), (624,) | clean test |
  | `corr_logits` | (13, 5, 624, 2) | type × severity × X-ray |
  | `corr_mc` | (13, 5, 624) | MC dropout p(pneumonia) |
  | `types` | (13,) | type names, 8 seen then 5 unseen |

- §9 checks that the val accuracy recomputed here equals the val accuracy stored in each checkpoint.

### `src/calibration.py`: temperature scaling and metrics
- **Proposal:** Section 2: *"one positive temperature is fit by minimizing calibration NLL"* and *"Reported metrics include ECE, Brier score, NLL, accuracy at a 0.5 threshold, and ROC AUC."*
- `fit_temperature(logits, y)`: finds one T > 0 that minimizes NLL. It searches log T in [0.05, 20].
  - T > 1 softens overconfident predictions.
  - Temperature scaling **never changes the predicted class**, so accuracy and AUC are the same for softmax and every TS strategy.
- `probs_from_logits(logits, T)`: p(pneumonia) = softmax(logits / T).
- **Metrics**, all computed on p(pneumonia), so every method is scored the same way:
  - `ece`: 15 equal-width bins on [0, 1], using max-class confidence (Guo et al.). With two classes, confidence is always at least 0.5.
  - `brier`: the **binary** Brier score, mean (p − y)². The two-class multi-class version is exactly twice this.
  - `nll`
  - `accuracy`: 0.5 threshold
  - `auc`
  - `all_metrics`: all five at once
- `reliability_bins`: per-bin count, confidence and accuracy, for the reliability diagrams.
- Self-checks: run `python -m src.calibration`. They confirm a fitted T recovers a known temperature and that ECE is about 0 on perfectly calibrated data.

### `notebooks/calibration.ipynb`: temperature scaling, MC dropout and the H2/H3 tests
- **Proposal:** Section 2, the three strategies, the half-B tests, bootstrap and figures.
- Runs in about 1.5 minutes, mostly the bootstrap. It never runs a model; it only reads `outputs/preds/`.
- **Outputs:**
  - `outputs/results/`: `temperatures.csv`, `metrics_per_seed.csv`, `gains_vs_softmax.csv`, `main_results.csv`, `ece_gain_by_type_s4-5.csv`
  - `outputs/figures/`: `ece_vs_severity`, `ece_gain_heatmap`, `reliability_diagrams`, each as `.png` and `.pdf`
- **H3 is reported three ways,** because "helps less on unseen types" can be read as a smaller absolute gain, a smaller relative gain, or more ECE left over. Section 10 of the notebook explains each.
- **Methods compared:**

  | Method | Temperature fit on |
  |---|---|
  | Softmax | nothing (T = 1) |
  | TS (i) clean | clean val |
  | TS (ii) mild seen | half A, seen types, severities 1–2 |
  | TS (iii) all seen | half A, seen types, severities 1–5 |
  | MC dropout | nothing (30-pass average) |

  This gives one T per seed per strategy, so 15 temperatures in total.
- **Evaluation, on half B only:**

  | Setting | Used for |
  |---|---|
  | Clean | baseline |
  | All corrupted, and each severity separately | H2 |
  | Seen types at severities 4–5 vs unseen types at severities 4–5 | H3, mild-to-severe transfer |

- **Statistics:**
  - Paired bootstrap that resamples half-B X-ray ids. All corrupted versions of an X-ray stay together, and every method uses the same draws.
  - Seed variability reported separately, as mean ± std over the 5 seeds.
- **Figures:**
  - ECE vs severity, with seen and unseen shown separately
  - Heatmap of ECE improvement over softmax by corruption type
  - Reliability diagrams with bin counts
  - Main results table

### Other folders

| Folder | Contents | In git? |
|---|---|---|
| `splits/` | half A / B indices and the seen/unseen list | ✅ yes |
| `data/medmnist_c/` | MedMNIST-C `.npz` files | ❌ no, download separately |
| `models/` | the 5 final MobileNet V2 models (about 9 MB each) | ❌ no, currently git-ignored |
| `outputs/checkpoints/` | every training run, including ResNet-18 and AlexNet | ❌ no, too large (AlexNet is 228 MB) |
| `outputs/preds/` | saved predictions from `get_predictions.ipynb` | ❌ no, currently git-ignored |
| `outputs/backbone_selection.csv` | §7 ranking table | ❌ no, currently git-ignored |

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- Clean PneumoniaMNIST is downloaded automatically by `medmnist` the first time it's needed.
- Put the MedMNIST-C PneumoniaMNIST `.npz` files in `data/medmnist_c/`, or set `MEDMNISTC_DIR`.
- Training used Apple MPS. It falls back to CPU when MPS isn't available.

---

## Notes for the report

- **Data leakage safeguards:**
  - Half B is never used to fit anything.
  - Unseen corruption types are never used to fit anything.
  - Corrupted images are only used for calibration and evaluation, never for training.
- **Clean val is used three times:** to choose each model's best epoch, to choose the backbone, and to fit TS (i). This is standard (Guo et al. also fit T on val), but say so.
- **Accuracy is near its ceiling on clean data** (about 99% val accuracy), so the backbone choice came down to NLL.
- **TS cannot change accuracy or AUC.** Only ECE, Brier and NLL differ between softmax and the TS strategies. MC dropout averages probabilities over the 30 passes, so its predictions, and therefore its accuracy and AUC, can differ slightly.
- **Reproducibility:**
  - Retraining ResNet-18 with seed 0 gave exactly the same results.
  - Training uses seeds 0–4. The split uses seed 42. The MC dropout masks are seeded per model.
