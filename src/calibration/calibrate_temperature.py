# src/calibration/calibrate_temperature.py
# Fit the temperature T on VALIDATION logits (L-BFGS on NLL) with the melanoma logit bias applied, then save
# temperature_calibration.pt, the file predict_single_image.py reads.
#   probabilities = softmax((logits + mel_bias * e_mel) / T)
#
#   python src/calibration/calibrate_temperature.py --logits models/ENS_logits.npz --out models/temperature_calibration.pt
# Expected with mel-bias 0.5: T = 1.9620  (mel-bias 0 gives 1.991)

import argparse
import numpy as np, torch
from sklearn.metrics import accuracy_score

p = argparse.ArgumentParser()
p.add_argument("--logits", default="models/ENS_logits.npz")
p.add_argument("--out", default="models/temperature_calibration.pt")
p.add_argument("--mel-bias", type=float, default=0.5)
args = p.parse_args()

d = np.load(args.logits, allow_pickle=True)
CLASSES = [str(c) for c in d["classes"]]
mel = CLASSES.index("mel")
zv, yv = torch.tensor(d["val_logits"], dtype=torch.float32), torch.tensor(d["val_y"])
zt, yt = torch.tensor(d["test_logits"], dtype=torch.float32), torch.tensor(d["test_y"])
bias = torch.zeros(len(CLASSES)); bias[mel] = args.mel_bias

# ---- fit log T by L-BFGS on validation NLL ---------------------------------------------------------
logT = torch.zeros(1, requires_grad=True)
opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy((zv + bias) / logT.exp(), yv)
    loss.backward()
    return loss


opt.step(closure)
T = float(logT.exp().detach())
print(f"mel bias = {args.mel_bias} | fitted temperature T = {T:.4f}")


# ---- before / after ----------------------------------------------------------------------------------
def ece(p, y, n_bins=15):
    conf, pred = p.max(1)
    correct = (pred == y).float()
    e, edges = 0.0, torch.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.float().mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def report(z, y, calibrated):
    p = torch.softmax((z + bias) / T, 1) if calibrated else torch.softmax(z, 1)
    pred = p.argmax(1)
    nll = -torch.log(p[torch.arange(len(y)), y] + 1e-12).mean()
    brier = ((p - torch.nn.functional.one_hot(y, p.shape[1])) ** 2).sum(1).mean()
    mr = (pred[y == mel] == mel).float().mean()
    return f"acc {accuracy_score(y, pred):.4f} | nll {nll:.4f} | brier {brier:.4f} | ece {ece(p, y):.4f} | mel recall {mr:.4f}"


for name, z, y in [("VAL ", zv, yv), ("TEST", zt, yt)]:
    print(f"{name} raw        : {report(z, y, False)}")
    print(f"{name} calibrated : {report(z, y, True)}")

torch.save({"temperature": T, "mel_bias": args.mel_bias, "classes": CLASSES}, args.out)
print("saved", args.out)
