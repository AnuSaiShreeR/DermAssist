# DermAssist

Image-only skin-lesion classifier (ResNet18, 7 HAM10000 classes) with post-hoc calibration, Grad-CAM explanations and a
rule-based decision layer that turns calibrated probabilities into a clinical action.

```
image ──► predict_single_image.py ──► JSON (calibrated probabilities + Grad-CAM) ──► decision_layer.py ──► action + explanation
```

## Repository layout

```
DermAssist/
├── README.md  requirements.txt  .gitignore
├── data/                       # splits.csv, train_extended.csv, images (not committed)
├── models/                     # P2b_seed0_best.pt, ENS_logits.npz, temperature_calibration.pt (not committed)
├── outputs/                    # Grad-CAM images, calibration plots, stability results (not committed)
└── src/
    ├── data/prepare_data.py                      # lesion-grouped split (+ ISIC 2019 extension of train)
    ├── training/train_resnet18.py                # trains the model, writes checkpoint + ENS_logits.npz
    ├── calibration/
    │   ├── calibrate_temperature.py              # fits T (with melanoma bias) -> temperature_calibration.pt
    │   ├── compare_calibration_methods.py        # temperature / vector / Dirichlet / isotonic comparison
    │   ├── logit_adjustment_analysis.py          # HAM-prior correction, tau logit adjustment, thresholds
    │   └── melanoma_bias_sweep.py                # recall vs accuracy for the melanoma logit bias
    ├── explainability/
    │   ├── gradcam_utils.py                      # Grad-CAM on layer4, heatmap + overlay + lesion focus score
    │   └── stability_analysis.py                 # Grad-CAM SSIM under noise / brightness / JPEG
    ├── inference/
    │   ├── dermassist_model.py                   # model loading, preprocessing, TTA, calibration
    │   ├── predict_single_image.py               # one image -> prediction JSON (+ Grad-CAM)
    │   └── verify_pipeline.py                    # checks the pipeline reproduces the training logits
    └── decision/decision_layer.py                # probabilities -> risk level + action (reads JSON on stdin)
```

## 1. Setup

*Windows (PowerShell):*
powershell
git clone <your-repo-url> DermAssist
cd DermAssist
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.venv\Scripts\Activate.ps1
pip install -r requirements.txt


*macOS / Linux:*
bash
git clone <your-repo-url> DermAssist && cd DermAssist
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt


Python 3.10 to 3.13 is recommended. Very new versions (3.15) may lack wheels for some packages.
For the optional stability check also run pip install scikit-image.

## 2. Files to download

Everything large is kept out of git (see `.gitignore`). From the Kaggle dataset **`aishrajesh/dermassist-trackb-weights`** (or the notebook output):

| File | Put in | Needed for |
|---|---|---|
| `P2b_seed0_best.pt` | `models/` | **running the model**, verify, stability |
| `ENS_logits.npz` | `models/` | calibration scripts, verify |
| `temperature_calibration.pt` | `models/` | **running the model** (or generate it, step 3) |
| `splits.csv` | `data/` | verify, stability (or regenerate with `prepare_data.py`) |
| `phase2b_results.csv` | `models/` | reference only |

Only for retraining / verify / stability:
- **HAM10000** (images + `HAM10000_metadata.csv`) - Kaggle "Skin Cancer MNIST: HAM10000".
- **ISIC 2019** (images + `ISIC_2019_Training_GroundTruth.csv`) - optional, adds training images only.

To just run predictions you need the checkpoint and `temperature_calibration.pt`, nothing else.

## 3. Run the model on one image

```bash
# if you only have ENS_logits.npz, create the calibration file first (T = 1.9620 with mel-bias 0.5)
python src/calibration/calibrate_temperature.py --logits models/ENS_logits.npz --out models/temperature_calibration.pt

python src/inference/predict_single_image.py --image lesion.jpg \
    --checkpoint models/P2b_seed0_best.pt \
    --temperature-file models/temperature_calibration.pt \
    --gradcam | python src/decision/decision_layer.py --pretty
```

Run from the repo root. The scripts also work from any folder when called by their full path; the short form
`python predict_single_image.py ... | python decision_layer.py --pretty` works if you `cd` to a folder that holds copies of both files.

Useful options: `--stability-check` (re-runs on 4 mild perturbations and adds a `stability` block), `--no-tta`,
`--gradcam-target-class mel`, `--gradcam-output-dir outputs/explainability`, `--lesion-mask mask.png`, `--device cpu|cuda`.
Grad-CAM images are written to `outputs/explainability/`. Logs go to stderr, stdout is JSON only.

## 4. Reproduce from scratch

```bash
python src/data/prepare_data.py --ham-dir /path/to/ham10000 --isic-dir /path/to/isic2019      # data/splits.csv, data/train_extended.csv
python src/training/train_resnet18.py --splits data/splits.csv --extended data/train_extended.csv --out-dir models
python src/calibration/calibrate_temperature.py --logits models/ENS_logits.npz --out models/temperature_calibration.pt
python src/calibration/compare_calibration_methods.py --logits models/ENS_logits.npz --out-dir outputs
python src/calibration/logit_adjustment_analysis.py --logits models/ENS_logits.npz
python src/calibration/melanoma_bias_sweep.py --logits models/ENS_logits.npz
python src/explainability/stability_analysis.py --checkpoint models/P2b_seed0_best.pt --splits data/splits.csv --ham-dir /path/to/ham10000
python src/inference/verify_pipeline.py --image-root /path/to/ham10000
```
Training caches all resized images in RAM (about 4.3 GB with the ISIC extension); a GPU is strongly recommended.

## 5. Reference results (HAM10000 test split, fold 0)

| | accuracy | NLL | Brier | ECE | melanoma recall |
|---|---|---|---|---|---|
| raw | 0.8543 | 0.4447 | 0.2114 | 0.0605 | 0.4589 |
| calibrated (T = 1.9620, mel bias 0.5) | 0.8501 | 0.3969 | 0.2078 | 0.0315 | 0.5479 |

`verify_pipeline.py` should report a max logit difference of about 2.5e-5 and calibrated test accuracy 0.8501.

## Method notes

- Split: `StratifiedGroupKFold` (7 folds, seed 42) grouped by `lesion_id`: fold 0 = test, fold 1 = validation. ISIC 2019 images (HAM10000 duplicates removed) are added to the training set only.
- Model: ImageNet ResNet18, 256x256, head `Dropout(0.3) + Linear(512, 7)`, plain cross-entropy, AdamW with layer-wise LR (2e-5 / 5e-5 / 2e-4 / 1e-3), cosine schedule, 16 epochs, best epoch by validation accuracy, 4-flip TTA.
- Calibration: `softmax((logits + beta * e_mel) / T)`, T fitted on validation NLL.
- Decision layer: rule-based thresholds (0.45 / 0.15 / 0.70), HIGH-risk classes mel / bcc / akiec, six-level escalation ladder.

**Research prototype, not a medical device. Output must not replace clinical judgement.**
