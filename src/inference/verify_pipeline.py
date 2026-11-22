# src/inference/verify_pipeline.py
# Check that the standalone inference pipeline reproduces the training run: recompute the TEST logits from the
# checkpoint + HAM10000 images (4-flip TTA) and compare with ENS_logits.npz, then apply the calibration.
# Expected: max |logit diff| ~ 2.5e-5 and calibrated test accuracy 0.8501.
#
#   python src/inference/verify_pipeline.py --checkpoint models/P2b_seed0_best.pt --logits models/ENS_logits.npz \
#          --splits data/splits.csv --image-root /path/to/ham10000 --temperature-file models/temperature_calibration.pt
# --skip-images: skip the image pass and only check the calibration arithmetic on the saved logits.

import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dermassist_model import CLASSES, load_model, load_calibration, preprocess, tta_logits, calibrate

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="models/P2b_seed0_best.pt")
p.add_argument("--logits", default="models/ENS_logits.npz")
p.add_argument("--splits", default="data/splits.csv")
p.add_argument("--temperature-file", default="models/temperature_calibration.pt")
p.add_argument("--image-root", default=None, help="folder with the HAM10000 jpgs (searched recursively); default = paths in splits.csv")
p.add_argument("--skip-images", action="store_true")
p.add_argument("--batch-size", type=int, default=64)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
d = np.load(args.logits, allow_pickle=True)
assert [str(c) for c in d["classes"]] == CLASSES, "class order mismatch"
zt, yt = d["test_logits"], d["test_y"]
T, beta = load_calibration(args.temperature_file)
print(f"temperature {T:.4f} | mel bias {beta}")

if not args.skip_images:
    df = pd.read_csv(args.splits)
    test_df = df[df.split == "test"].reset_index(drop=True)
    if args.image_root:
        paths = {f[:-4]: os.path.join(r, f) for r, _, fs in os.walk(args.image_root) for f in fs if f.lower().endswith(".jpg")}
        test_df["path"] = test_df["image_id"].map(paths)
    assert len(test_df) == len(zt), f"split has {len(test_df)} test rows but logits have {len(zt)}"
    model = load_model(args.checkpoint, device)
    out = []
    for i in range(0, len(test_df), args.batch_size):
        x = torch.cat([preprocess(q) for q in test_df["path"][i:i + args.batch_size]]).to(device)
        out.append(tta_logits(model, x).cpu())
    zt_new = torch.cat(out).numpy()
    print(f"max |logit diff| vs ENS_logits.npz: {np.abs(zt_new - zt).max():.2e}  (expected ~2.5e-5)")
    zt = zt_new

pr = calibrate(torch.tensor(zt, dtype=torch.float32), T, beta).numpy()
print(f"calibrated TEST accuracy: {(pr.argmax(1) == yt).mean():.4f}  (expected 0.8501)")
