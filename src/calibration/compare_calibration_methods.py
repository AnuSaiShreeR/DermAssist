# src/calibration/compare_calibration_methods.py
# Compare post-hoc calibration methods (temperature / vector / Dirichlet / isotonic) on the saved validation logits,
# evaluate on test, plot reliability diagrams and show how calibration changes the malignant-flagging rule.
# Source: temperature notebook cell 4.   CPU, seconds.
#
#   python src/calibration/compare_calibration_methods.py --logits models/ENS_logits.npz --out-dir outputs

import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

p = argparse.ArgumentParser()
p.add_argument("--logits", default="models/ENS_logits.npz")
p.add_argument("--out-dir", default="outputs")
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
d = np.load(args.logits, allow_pickle=True)
zv, yv, zt, yt = d["val_logits"], d["val_y"], d["test_logits"], d["test_y"]
CLASSES = list(d["classes"]); K = len(CLASSES)
Yv = np.eye(K)[yv]

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

# ---- metrics -----------------------------------------------------------------------------
def ece_top(p, y, n_bins=15):
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    edges, e = np.linspace(0, 1, n_bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e

def ece_classwise(p, y, n_bins=15):      # calibration of every class probability, not just top-1
    edges, tot = np.linspace(0, 1, n_bins + 1), 0.0
    for k in range(p.shape[1]):
        pk, yk = p[:, k], (y == k).astype(float)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (pk > lo) & (pk <= hi)
            if m.any(): tot += m.mean() * abs(yk[m].mean() - pk[m].mean())
    return tot / p.shape[1]

def aurc(p, y):                           # risk-coverage: error when keeping only the most confident cases
    order = np.argsort(-p.max(1))
    err = (p.argmax(1)[order] != y[order]).astype(float)
    return (np.cumsum(err) / np.arange(1, len(y) + 1)).mean()

def report(p, y):
    pred = p.argmax(1)
    return dict(acc=accuracy_score(y, pred), bal_acc=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro"),
                ECE=ece_top(p, y), cwECE=ece_classwise(p, y),
                NLL=-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean(),
                Brier=((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean(),
                AURC=aurc(p, y))

# ---- 1. temperature scaling: z / T  (1 parameter) -----------------------------------------
def nll_T(t):
    tt = np.exp(t[0]); q = softmax(zv / tt)
    return -np.log(q[np.arange(len(yv)), yv] + 1e-12).mean()
temp = float(np.exp(minimize(nll_T, [0.0], method="L-BFGS-B").x[0]))

# ---- 2. vector scaling: z * a + b  (2K parameters, per-class temperature + bias) ----------
def nll_vs(w):
    a, b = w[:K], w[K:]; q = softmax(zv * a + b)
    loss = -np.log(q[np.arange(len(yv)), yv] + 1e-12).mean()
    g = (q - Yv) / len(yv)
    return loss, np.concatenate([(g * zv).sum(0), g.sum(0)])
w = minimize(nll_vs, np.concatenate([np.ones(K), np.zeros(K)]), jac=True, method="L-BFGS-B").x
va, vb = w[:K], w[K:]

# ---- 3. Dirichlet calibration: W log(p) + b, off-diagonal + bias L2 (ODIR) ----------------
LAM = 1e-3
lv = np.log(softmax(zv) + 1e-12)
offdiag = 1 - np.eye(K)
def nll_dir(w):
    W, b = w[:K * K].reshape(K, K), w[K * K:]
    q = softmax(lv @ W.T + b)
    loss = -np.log(q[np.arange(len(yv)), yv] + 1e-12).mean() + LAM * ((W * offdiag) ** 2).sum() + LAM * (b ** 2).sum()
    g = (q - Yv) / len(yv)
    gW = g.T @ lv + 2 * LAM * W * offdiag
    return loss, np.concatenate([gW.ravel(), g.sum(0) + 2 * LAM * b])
w = minimize(nll_dir, np.concatenate([np.eye(K).ravel(), np.zeros(K)]), jac=True, method="L-BFGS-B").x
DW, Db = w[:K * K].reshape(K, K), w[K * K:]

# ---- 4. isotonic regression, one-vs-rest, then renormalise --------------------------------
pv_raw, pt_raw = softmax(zv), softmax(zt)
iso = [IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv_raw[:, k], yv == k) for k in range(K)]
def iso_apply(p):
    q = np.stack([iso[k].predict(p[:, k]) for k in range(K)], 1) + 1e-6
    return q / q.sum(1, keepdims=True)

# ---- apply all methods on TEST ------------------------------------------------------------
probs = {
    "uncalibrated":  pt_raw,
    "temperature":   softmax(zt / temp),
    "vector":        softmax(zt * va + vb),
    "dirichlet":     softmax(np.log(pt_raw + 1e-12) @ DW.T + Db),
    "isotonic":      iso_apply(pt_raw),
}
res = pd.DataFrame({m: report(p, yt) for m, p in probs.items()}).T
print(f"learned temperature = {temp:.3f}  (T > 1 means the model was overconfident)\n")
print(res.round(4))
res.to_csv(f"{args.out_dir}/calib_results.csv")
np.savez(f"{args.out_dir}/calib_params.npz", T=temp, vector_a=va, vector_b=vb, dirichlet_W=DW, dirichlet_b=Db)

# ---- reliability diagrams -----------------------------------------------------------------
fig, axes = plt.subplots(1, len(probs), figsize=(4 * len(probs), 4))
edges = np.linspace(0, 1, 16)
for ax, (m, p) in zip(axes, probs.items()):
    conf, correct = p.max(1), (p.argmax(1) == yt)
    accs, confs, cnts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mk = (conf > lo) & (conf <= hi)
        if mk.any(): accs.append(correct[mk].mean()); confs.append(conf[mk].mean()); cnts.append(mk.sum())
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.bar(confs, accs, width=1 / 15, edgecolor="k", alpha=0.7)
    ax.set_title(f"{m}\nECE={res.loc[m, 'ECE']:.3f}"); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
plt.tight_layout(); plt.savefig(f"{args.out_dir}/reliability_all.png", dpi=150); plt.close()

# ---- does calibration change the clinical flagging rule? (TEST) ---------------------------------
mal = [CLASSES.index(c) for c in ("mel", "bcc", "akiec")]; ism = np.isin(yt, mal)
print("\nflag a patient if any of mel/bcc/akiec has probability >= thr.  Each cell: flagged % of all images / malignant cases caught %")
print(f"{'method':13s} | thr 0.30        | thr 0.20        | thr 0.10")
for m, p in probs.items():
    cells = []
    for thr in [0.30, 0.20, 0.10]:
        f = (p[:, mal] >= thr).any(axis=1); cells.append(f"{f.mean():5.1%} / {f[ism].mean():5.1%}")
    print(f"{m:13s} | " + " | ".join(cells))
