# src/explainability/stability_analysis.py
# Explanation-stability check: SSIM between the clean Grad-CAM map and the map under noise / brightness / JPEG
# perturbations on the HAM10000 test split, plus confidence change and prediction-flip rate.
# Source: temperature notebook cell 3.   Needs the checkpoint, splits.csv and the HAM10000 images (GPU recommended).
#
#   python src/explainability/stability_analysis.py --checkpoint models/P2b_seed0_best.pt --splits data/splits.csv \
#          --temperature-file models/temperature_calibration.pt --out-dir outputs
#
# The paths in splits.csv must point to the images on this machine (data/splits.csv comes from prepare_data.py).
# If you use the Kaggle splits.csv, pass --ham-dir so the paths are re-resolved from the image_id.

import argparse, io, os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
from torchvision import models
from skimage.metrics import structural_similarity as ssim
from scipy.stats import spearmanr

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="models/P2b_seed0_best.pt")
p.add_argument("--splits", default="data/splits.csv")
p.add_argument("--temperature-file", default="models/temperature_calibration.pt")
p.add_argument("--ham-dir", default=None, help="re-resolve image paths from image_id under this folder")
p.add_argument("--out-dir", default="outputs")
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
IMG = 256
TEMP = float(torch.load(args.temperature_file, map_location="cpu")["temperature"])   # calibrated confidences

df = pd.read_csv(args.splits)
CLASSES = sorted(df["dx"].unique())
df["y"] = df["dx"].map({c: i for i, c in enumerate(CLASSES)})
test_df = df[df.split == "test"].reset_index(drop=True)
if args.ham_dir:
    paths = {f[:-4]: os.path.join(r, f) for r, _, fs in os.walk(args.ham_dir) for f in fs if f.lower().endswith(".jpg")}
    test_df["path"] = test_df["image_id"].map(paths)

# ---- load the trained model -------------------------------------------------------------------------------
ck = torch.load(args.checkpoint, map_location="cpu")
backbone = models.resnet18(); backbone.fc = nn.Identity()
head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, len(CLASSES)))
backbone.load_state_dict(ck["backbone"]); head.load_state_dict(ck["head"])
backbone.to(device).eval(); head.to(device).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def prep(arr):                    # list of HxWx3 uint8 -> normalised tensor
    x = torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).float().div(255).to(device)
    return (x - mean) / std


# ---- standard Grad-CAM on layer4 (same method as the pipeline) ----------------------------------------------
def gradcam(x, target=None):
    b = backbone
    feats = b.layer4(b.layer3(b.layer2(b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(x))))))))
    logits = head(feats.mean((2, 3)))
    tgt = logits.argmax(1) if target is None else target
    g = torch.autograd.grad(logits.gather(1, tgt[:, None]).sum(), feats)[0]
    cam = F.relu((g.mean((2, 3), keepdim=True) * feats).sum(1))                        # B x 8 x 8
    cam = F.interpolate(cam[:, None], size=(64, 64), mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)                                # each map scaled to [0,1]
    prob = torch.softmax(logits.detach() / TEMP, 1)
    return cam.detach().cpu().numpy(), prob.cpu().numpy(), tgt

# ---- perturbations (the things a clinic photo/scan realistically changes) ------------------------------------
rng = np.random.default_rng(0)
def noise(a, s):  return np.clip(a + rng.normal(0, s * 255, a.shape), 0, 255).astype(np.uint8)
def bright(a, f): return np.asarray(ImageEnhance.Brightness(Image.fromarray(a)).enhance(f))
def jpeg(a, q):
    buf = io.BytesIO(); Image.fromarray(a).save(buf, "JPEG", quality=q); return np.asarray(Image.open(buf).convert("RGB"))
PERT = {"noise 0.03": lambda a: noise(a, 0.03), "noise 0.06": lambda a: noise(a, 0.06),
        "bright x0.8": lambda a: bright(a, 0.8), "bright x1.2": lambda a: bright(a, 1.2),
        "jpeg q40": lambda a: jpeg(a, 40),       "jpeg q15": lambda a: jpeg(a, 15)}

# ---- test images (HAM10000 test split only) -----------------------------------------------------------------
X = np.stack([np.asarray(Image.open(q).convert("RGB").resize((IMG, IMG))) for q in test_df["path"]])
y = test_df["y"].values
BS = 64

# ---- clean pass ------------------------------------------------------------------------------------------------
cam0, p0, pred0 = [], [], []
for i in range(0, len(X), BS):
    c, p, t = gradcam(prep(X[i:i + BS])); cam0.append(c); p0.append(p); pred0.append(t.cpu().numpy())
cam0, p0, pred0 = np.concatenate(cam0), np.concatenate(p0), np.concatenate(pred0)
print("sanity: clean accuracy (no TTA) =", round((pred0 == y).mean(), 4), " <- should be close to 0.848")

# ---- perturbed passes: explain the SAME class the clean image was predicted as -----------------------------------
rows, ex = [], {}
for name, f in PERT.items():
    ssims, dconf, flips = [], [], []
    for i in range(0, len(X), BS):
        Xp = np.stack([f(a) for a in X[i:i + BS]]); tg = torch.from_numpy(pred0[i:i + BS]).to(device)
        c, p, _ = gradcam(prep(Xp), target=tg); n = np.arange(len(c)); k = pred0[i:i + BS]
        ssims += [ssim(cam0[i + j], c[j], data_range=1.0) for j in n]
        dconf += list(np.abs(p0[i + n, k] - p[n, k])); flips += list(p.argmax(1) != k)
        if i == 0: ex[name] = c
    rows.append(pd.DataFrame({"pert": name, "ssim": ssims, "dconf": dconf, "flip": flips, "y": y, "pred": pred0, "correct": pred0 == y}))
R = pd.concat(rows); R.to_csv(f"{args.out_dir}/stability_per_image.csv", index=False)

# ---- results -----------------------------------------------------------------------------------------------------
S = R.groupby("pert", sort=False).agg(ssim_mean=("ssim", "mean"), ssim_median=("ssim", "median"),
                                      conf_change=("dconf", "mean"), flip_rate=("flip", "mean"))
S["spearman(ssim, conf change)"] = [spearmanr(g["ssim"], g["dconf"])[0] for _, g in R.groupby("pert", sort=False)]
print("\nExplanation + confidence stability under perturbation (test set, 1.0 = unchanged heatmap):"); print(S.round(3))
S.to_csv(f"{args.out_dir}/stability_summary.csv")
print("\nmean heatmap SSIM by TRUE class (all perturbations):"); print(R.groupby(R["y"].map(dict(enumerate(CLASSES))))["ssim"].mean().round(3))
print("\nmean heatmap SSIM, correct vs wrong prediction:"); print(R.groupby("correct")["ssim"].mean().round(3))

# ---- figure: 3 melanoma test images, clean heatmap vs perturbed heatmaps ---------------------------------------------
idx = [i for i in range(BS) if y[i] == CLASSES.index("mel")][:3] or [0, 1, 2]       # melanomas among the first batch
if True:
    fig, ax = plt.subplots(len(idx), 1 + 1 + len(PERT), figsize=(2 * (2 + len(PERT)), 2 * len(idx)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(idx):
        ax[r, 0].imshow(X[i]); ax[r, 1].imshow(X[i]); ax[r, 1].imshow(cam0[i], extent=(0, IMG, IMG, 0), cmap="jet", alpha=0.45)
        for c, name in enumerate(PERT): ax[r, 2 + c].imshow(ex[name][i], cmap="jet", vmin=0, vmax=1)
    for a, t in zip(ax[0], ["image", "clean"] + list(PERT)): a.set_title(t, fontsize=8)
    for a in ax.ravel(): a.axis("off")
    plt.tight_layout(); plt.savefig(f"{args.out_dir}/stability_examples.png", dpi=130); plt.close()
