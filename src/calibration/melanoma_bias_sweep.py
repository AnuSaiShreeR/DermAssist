# src/calibration/melanoma_bias_sweep.py
# Melanoma logit-bias sweep: recall vs accuracy trade-off. beta = 0.5 is the value used by the pipeline.
# Source: temperature notebook cell 6.   CPU, seconds.
#
#   python src/calibration/melanoma_bias_sweep.py --logits models/ENS_logits.npz

import argparse
import numpy as np
from sklearn.metrics import accuracy_score

p = argparse.ArgumentParser()
p.add_argument("--logits", default="models/ENS_logits.npz")
args = p.parse_args()
d = np.load(args.logits, allow_pickle=True)
zv, yv, zt, yt = d["val_logits"], d["val_y"], d["test_logits"], d["test_y"]; C = [str(c) for c in d["classes"]]; mel = C.index("mel")
def ev(z, y):
    p = z.argmax(1); return accuracy_score(y, p), (p[y == mel] == mel).mean(), (y[p == mel] == mel).mean()
print("bias on the MEL logit | val acc, mel recall | test acc, mel recall, mel precision")
for b in [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
    o = np.zeros(len(C)); o[mel] = b; a = ev(zv + o, yv); t = ev(zt + o, yt)
    print(f"{b:4.2f} | {a[0]:.3f} {a[1]:.3f} | {t[0]:.3f} {t[1]:.3f} {t[2]:.3f}")
