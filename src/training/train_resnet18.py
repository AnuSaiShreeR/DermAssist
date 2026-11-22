# src/training/train_resnet18.py
# Image-only ResNet18, plain CE, 256px, layer-wise LR AdamW + cosine, keep the best-val-accuracy epoch, 4-flip TTA.
# Source: train notebook cells 1, 3, 8 (metadata-fusion option of the notebook removed: the final model is image-only).
#
#   python src/training/train_resnet18.py --splits data/splits.csv --extended data/train_extended.csv --out-dir models
#
# Writes <out-dir>/P2b_seed{seed}_best.pt, phase2b_results.csv and ENS_logits.npz (val/test logits for calibration).
# Note: all images are cached resized in RAM (~4.3 GB with the ISIC extension). Use a GPU; CPU works but is slow.

import argparse, copy, os, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn
import torchvision.transforms as TF
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import models
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report

p = argparse.ArgumentParser()
p.add_argument("--splits", default="data/splits.csv")
p.add_argument("--extended", default="data/train_extended.csv", help="ISIC 2019 extra training images (skipped if file is missing)")
p.add_argument("--out-dir", default="models")
p.add_argument("--img", type=int, default=256)
p.add_argument("--epochs", type=int, default=16)
p.add_argument("--batch-size", type=int, default=64)
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--workers", type=int, default=4)
args = p.parse_args()

IMG, EPOCHS = args.img, args.epochs
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(args.out_dir, exist_ok=True)

# ---- data ------------------------------------------------------------------------------------------
df = pd.read_csv(args.splits)
CLASSES = sorted(df["dx"].unique())
K = len(CLASSES)
df["y"] = df["dx"].map({c: i for i, c in enumerate(CLASSES)})
train_df, val_df, test_df = [df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"]]
if os.path.exists(args.extended):
    ext = pd.read_csv(args.extended)
    train_df = pd.concat([train_df, ext[["image_id", "dx", "path", "y"]]], ignore_index=True)
print("device:", device, "| train / val / test:", len(train_df), len(val_df), len(test_df))


def load_img(path): return np.asarray(Image.open(path).convert("RGB").resize((IMG, IMG)))
def load_all(d):
    with ThreadPoolExecutor(4) as ex: return np.stack(list(ex.map(load_img, d["path"])))
X_train, X_val, X_test = load_all(train_df), load_all(val_df), load_all(test_df)
print("cached:", X_train.shape, X_val.shape, X_test.shape)

norm = TF.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
aug = TF.Compose([TF.RandomResizedCrop(IMG, scale=(0.7, 1.0)), TF.RandomHorizontalFlip(),
                  TF.RandomVerticalFlip(), TF.RandomRotation(30), TF.ColorJitter(0.2, 0.2, 0.2, 0.0)])


class DS(torch.utils.data.Dataset):
    def __init__(self, X, y, train): self.X, self.y, self.train = X, y, train
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).permute(2, 0, 1)
        if self.train: x = aug(x)
        return norm(x.float() / 255), int(self.y[i])


dl_val = torch.utils.data.DataLoader(DS(X_val, val_df["y"].values, False), batch_size=128, num_workers=args.workers)
dl_test = torch.utils.data.DataLoader(DS(X_test, test_df["y"].values, False), batch_size=128, num_workers=args.workers)
loss_fn = nn.CrossEntropyLoss()      # plain CE (class weighting did not help accuracy)


# ---- metrics + prediction ------------------------------------------------------------------------------
def metrics(logits, y, n_bins=15):
    pr = torch.softmax(torch.tensor(logits), 1).numpy()
    conf, pred = pr.max(1), pr.argmax(1)
    correct = (pred == y).astype(float)
    ece, edges = 0.0, np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    nll = -np.log(pr[np.arange(len(y)), y] + 1e-12).mean()
    brier = ((pr - np.eye(pr.shape[1])[y]) ** 2).sum(1).mean()
    return dict(acc=accuracy_score(y, pred), bal_acc=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"), ECE=ece, NLL=nll, Brier=brier)


@torch.no_grad()
def predict(backbone, head, dl, tta):
    backbone.eval(); head.eval(); out, ys = [], []
    for x, y in dl:
        x = x.to(device)
        views = [x, torch.flip(x, [3]), torch.flip(x, [2]), torch.flip(x, [2, 3])] if tta else [x]
        out.append(torch.stack([head(backbone(v)).float() for v in views]).mean(0).cpu()); ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


# ---- train ---------------------------------------------------------------------------------------------
seed_val, seed_test, rows = [], [], {}
for seed in args.seeds:
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    dl_train = torch.utils.data.DataLoader(DS(X_train, train_df["y"].values, True), batch_size=args.batch_size,
                                           shuffle=True, num_workers=args.workers, drop_last=True)
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Identity()
    head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, K))
    backbone.to(device); head.to(device)

    early = (list(backbone.conv1.parameters()) + list(backbone.bn1.parameters())
             + list(backbone.layer1.parameters()) + list(backbone.layer2.parameters()))
    opt = torch.optim.AdamW([{"params": early, "lr": 2e-5},
                             {"params": backbone.layer3.parameters(), "lr": 5e-5},
                             {"params": backbone.layer4.parameters(), "lr": 2e-4},
                             {"params": head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best_acc, best_state, best_ep, t0 = -1.0, None, 0, time.time()
    for ep in range(EPOCHS):
        backbone.train(); head.train(); tot = 0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(head(backbone(x)), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        lv, yv = predict(backbone, head, dl_val, False)
        vl = nn.functional.cross_entropy(torch.tensor(lv), torch.tensor(yv)).item()
        va = accuracy_score(yv, lv.argmax(1)); vf = f1_score(yv, lv.argmax(1), average="macro")
        print(f"seed {seed} | ep {ep+1:2d} | {time.time()-t0:4.0f}s | train {tot/len(dl_train):.3f} | val loss {vl:.3f} | val acc {va:.3f} | val macro-F1 {vf:.3f}")
        if va > best_acc:                                   # keep the best-val-accuracy epoch
            best_acc, best_ep = va, ep + 1
            best_state = (copy.deepcopy(backbone.state_dict()), copy.deepcopy(head.state_dict()))

    print(f"keeping epoch {best_ep} (best val accuracy)")
    backbone.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])
    torch.save({"backbone": best_state[0], "head": best_state[1]}, f"{args.out_dir}/P2b_seed{seed}_best.pt")
    lt_plain, yt = predict(backbone, head, dl_test, False)
    lv_tta, yv = predict(backbone, head, dl_val, True)
    lt_tta, _ = predict(backbone, head, dl_test, True)
    rows[f"seed{seed}"] = metrics(lt_plain, yt); rows[f"seed{seed}+TTA"] = metrics(lt_tta, yt)
    seed_val.append(lv_tta); seed_test.append(lt_tta)
    del backbone, head, opt; torch.cuda.empty_cache()

# ---- results (TEST) -------------------------------------------------------------------------------------
ens_val, ens_test = np.mean(seed_val, 0), np.mean(seed_test, 0)
rows["ensemble+TTA"] = metrics(ens_test, yt)
res = pd.DataFrame(rows).T
print("\ntest results:"); print(res.round(4))
print(classification_report(yt, ens_test.argmax(1), target_names=CLASSES, digits=3))

res.to_csv(f"{args.out_dir}/phase2b_results.csv")
np.savez(f"{args.out_dir}/ENS_logits.npz", val_logits=ens_val, val_y=yv, test_logits=ens_test, test_y=yt,
         classes=CLASSES, seed_val=np.stack(seed_val), seed_test=np.stack(seed_test))
