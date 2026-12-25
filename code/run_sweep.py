"""Accuracy of every claim's quantum kernel as a function of the bandwidth alone (C still tuned in the inner loop)."""
import sys, os, time, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
import qk, claims
from run_claims import prep, select, data
CG = 2.0 ** np.arange(-8, 2.01, 0.5)
def one(c, f, tr, te, X, y):
    Z = prep(c["prep"], X, y, tr); inner = list(StratifiedKFold(3, shuffle=True, random_state=1000 + f).split(tr, y[tr])); out = []
    g0 = qk.gamma_scale(Z[tr]); D2 = qk.sqd(Z); rbf = select([1.0], lambda g: np.exp(-g * g0 * D2), y, tr, te, inner)[0]
    iu = np.triu_indices(min(len(tr), 300), 1); t = tr[:300]
    for w in CG:
        a, s, C = select([(p, w) for p in c["reps"]], lambda s: qk.qkernel(s[1] * Z, c["fam"], c["ent"], s[0]), y, tr, te, inner)
        out.append(dict(id=c["id"], fold=f, c=w, acc=a, rbf=rbf, reps=s[0], C=C, med=float(np.median(qk.qkernel(w * Z[t], c["fam"], c["ent"], s[0])[iu]))))
    return out
if __name__ == "__main__":
    out = sys.argv[1]
    for c in sorted(claims.MAIN, key=lambda c: c["id"] in ("A2", "A5", "A6", "A3")):
        t = time.time(); X, y, _ = data(c); R = 5 if len(y) <= 1000 else 2
        S = RepeatedStratifiedKFold(n_splits=5, n_repeats=R, random_state=2026).split(X if X.shape[1] < 100 else X[:, :2], y)
        r = Parallel(n_jobs=-1)(delayed(one)(c, f, tr, te, X, y) for f, (tr, te) in enumerate(S))
        pd.DataFrame([x for q in r for x in q]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print("sweep", c["id"], "%.0fs" % (time.time() - t), flush=True)
