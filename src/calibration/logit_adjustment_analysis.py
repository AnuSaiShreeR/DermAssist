# src/calibration/logit_adjustment_analysis.py
# Prior shift analysis on saved logits: HAM-prior correction, tau logit adjustment, and probability-threshold flagging.
# Source: temperature notebook cell 5.   CPU, seconds.
#
#   python src/calibration/logit_adjustment_analysis.py --logits models/ENS_logits.npz

import argparse
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score

p = argparse.ArgumentParser()
p.add_argument("--logits", default="models/ENS_logits.npz")
args = p.parse_args()
d=np.load(args.logits,allow_pickle=True)
zv,yv,zt,yt=d["val_logits"],d["val_y"],d["test_logits"],d["test_y"]; C=[str(c) for c in d["classes"]]
mel,bcc,ak=C.index("mel"),C.index("bcc"),C.index("akiec"); mal=[mel,bcc,ak]
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
ham=np.array([230,358,772,89,782,4796,89])/7116
ext=np.array([0.044,0.144,0.104,0.010,0.190,0.498,0.009]); ext=ext/ext.sum()
print("confusion rows (cols=pred):",C)
cm=confusion_matrix(yt,zt.argmax(1)); print("mel  ",cm[mel]); print("akiec",cm[ak]); print("bcc  ",cm[bcc])
def rec(z,y):
    p=z.argmax(1); r=lambda k:(p[y==k]==k).mean()
    return dict(acc=accuracy_score(y,p),bal=balanced_accuracy_score(y,p),mf1=f1_score(y,p,average="macro"),mel=r(mel),bcc=r(bcc),akiec=r(ak))
print("\n-- A: HAM-prior correction  z + log(ham) - log(train)  (val / test)")
for name,z0v,z0t in [("none",zv,zt),("prior-corr",zv+np.log(ham)-np.log(ext),zt+np.log(ham)-np.log(ext))]:
    print(name,"val",{k:round(v,3) for k,v in rec(z0v,yv).items()}); print(name,"TEST",{k:round(v,3) for k,v in rec(z0t,yt).items()})
print("\n-- B: logit adjustment  z - tau*log(prior_ext)   (tau picked on VAL: max val bal_acc)")
rows=[]
for tau in [0,0.25,0.5,0.75,1.0,1.25,1.5]:
    a=rec(zv-tau*np.log(ext),yv); b=rec(zt-tau*np.log(ext),yt)
    rows.append(dict(tau=tau,val_bal=a["bal"],val_mel=a["mel"],test_acc=b["acc"],test_bal=b["bal"],test_mel=b["mel"],test_bcc=b["bcc"],test_akiec=b["akiec"]))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\n-- C: calibrated (T=1.991) probability flagging, MEL only and any-malignant, test (flagged% / caught%)")
T=1.991; pt=sm(zt/T); pv=sm(zv/T); ism=np.isin(yt,mal); ismv=np.isin(yv,mal)
for thr in [0.30,0.20,0.15,0.10,0.07,0.05]:
    fm=pt[:,mel]>=thr; fa=(pt[:,mal]>=thr).any(1)
    print(f"thr {thr:.2f} | mel alone: flagged {fm.mean():5.1%} caught {fm[yt==mel].mean():5.1%} | any-malignant: flagged {fa.mean():5.1%} caught {fa[ism].mean():5.1%} mel {fa[yt==mel].mean():5.1%} bcc {fa[yt==bcc].mean():5.1%} akiec {fa[yt==ak].mean():5.1%}")
print("\n-- D: pick thr on VAL for >=90% malignant catch, report on TEST")
for thr in np.arange(0.30,0.01,-0.01):
    fv=(pv[:,mal]>=thr).any(1)
    if fv[ismv].mean()>=0.90: break
ft=(pt[:,mal]>=thr).any(1)
print(f"thr {thr:.2f}: val caught {fv[ismv].mean():.1%} flagged {fv.mean():.1%} | TEST caught {ft[ism].mean():.1%} (mel {ft[yt==mel].mean():.1%}) flagged {ft.mean():.1%}")
print("non-malignant images wrongly flagged on test:", f"{ft[~ism].mean():.1%}")
