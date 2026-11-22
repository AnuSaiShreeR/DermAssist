# src/data/prepare_data.py
# HAM10000 lesion-grouped split (+ optional ISIC 2019 extension of the training set).
# Source: train notebook cells 1, 2 and 6.
#
#   python src/data/prepare_data.py --ham-dir /path/to/ham10000 --isic-dir /path/to/isic2019
#
# --ham-dir  folder (searched recursively) with HAM10000_metadata.csv and the .jpg images
# --isic-dir folder (searched recursively) with ISIC_2019_Training_GroundTruth.csv and the .jpg images (optional)
# Writes data/splits.csv (HAM10000, split = train/val/test) and data/train_extended.csv (ISIC 2019 images added to training only).

import argparse, os, random
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--ham-dir", required=True)
p.add_argument("--isic-dir", default=None)
p.add_argument("--out-dir", default="data")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

from sklearn.model_selection import StratifiedGroupKFold

random.seed(args.seed); np.random.seed(args.seed)
os.makedirs(args.out_dir, exist_ok=True)


def find_images(root):
    paths = {}
    for r, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".jpg"):
                paths[f[:-4]] = os.path.join(r, f)
    return paths


# ---- 1. find HAM10000 ----------------------------------------------------------------------------
meta_path = None
for r, _, files in os.walk(args.ham_dir):
    if "HAM10000_metadata.csv" in files:
        meta_path = os.path.join(r, "HAM10000_metadata.csv")
assert meta_path, "HAM10000_metadata.csv not found under --ham-dir"
df = pd.read_csv(meta_path)[["image_id", "lesion_id", "dx"]]
df["path"] = df["image_id"].map(find_images(args.ham_dir))
assert df["path"].notna().all(), "some HAM10000 images were not found under --ham-dir"
print("images:", len(df), "| unique lesions:", df["lesion_id"].nunique())
print("lesions with >1 image:", (df.groupby("lesion_id").size() > 1).sum(), "<- these cause leakage in an image-level split")

# ---- 2. leak-free grouped split: no lesion appears in two splits ------------------------------------
CLASSES = sorted(df["dx"].unique())            # akiec bcc bkl df mel nv vasc (same order as ImageFolder)
df["y"] = df["dx"].map({c: i for i, c in enumerate(CLASSES)})

# 7 folds -> fold0 = test (~14%), fold1 = val (~14%), rest = train (~72%)
sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=args.seed)
df["fold"] = -1
for k, (_, idx) in enumerate(sgkf.split(df, df["y"], groups=df["lesion_id"])):
    df.loc[df.index[idx], "fold"] = k
df["split"] = np.where(df["fold"] == 0, "test", np.where(df["fold"] == 1, "val", "train"))
df.to_csv(os.path.join(args.out_dir, "splits.csv"), index=False)

for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    overlap = set(df[df.split == a].lesion_id) & set(df[df.split == b].lesion_id)
    print(f"lesion overlap {a}/{b}: {len(overlap)}")
print(pd.crosstab(df["split"], df["dx"]))

# ---- 3. ISIC 2019 extension (training set only) -----------------------------------------------------
if args.isic_dir:
    gt_path = None
    for r, _, files in os.walk(args.isic_dir):
        if "ISIC_2019_Training_GroundTruth.csv" in files:
            gt_path = os.path.join(r, "ISIC_2019_Training_GroundTruth.csv")
    assert gt_path, "ISIC_2019_Training_GroundTruth.csv not found under --isic-dir"
    gt = pd.read_csv(gt_path)

    # ISIC-2019 columns -> HAM10000 class codes. SCC and UNK are dropped to stay 7-class.
    col2dx = {"MEL": "mel", "NV": "nv", "BCC": "bcc", "AK": "akiec", "BKL": "bkl", "DF": "df", "VASC": "vasc"}
    gt = gt[gt[list(col2dx)].sum(axis=1) > 0].copy()
    gt["dx"] = gt[list(col2dx)].idxmax(axis=1).map(col2dx)
    gt = gt.rename(columns={"image": "image_id"})

    # ISIC-2019 already contains the HAM10000 images: remove them, otherwise HAM test images leak into training
    is_ham = gt["image_id"].isin(set(df["image_id"]))
    print("ISIC-2019 rows:", len(gt), "| already in HAM10000 (removed):", is_ham.sum())
    ext = gt[~is_ham][["image_id", "dx"]].copy()

    ext["path"] = ext["image_id"].map(find_images(args.isic_dir))
    print("added images without a file (dropped):", ext["path"].isna().sum())
    ext = ext.dropna(subset=["path"])
    ext["y"] = ext["dx"].map({c: i for i, c in enumerate(CLASSES)})
    ext = ext.dropna(subset=["y"]); ext["y"] = ext["y"].astype(int)
    ext[["image_id", "dx", "path", "y"]].to_csv(os.path.join(args.out_dir, "train_extended.csv"), index=False)

    train_df = df[df.split == "train"]
    print("\ntrain images:", len(train_df) + len(ext), "(HAM only was", len(train_df), ")")
    print("val / test untouched:", (df.split == "val").sum(), (df.split == "test").sum())
else:
    print("no --isic-dir given: train_extended.csv not written (training will use HAM10000 only)")
