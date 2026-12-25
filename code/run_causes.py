"""Which part of the protocol moves the quantum-classical gap? 2x2x2x2 design on four benchmark tasks."""
import sys, os, time, warnings, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
import qk, claims
from run_claims import prep, select, CQ, GM
def task(name):
    if name == "digits49":
        X, y = load_digits(return_X_y=True); m = (y == 4) | (y == 9); return X[m], (y[m] == 9).astype(int)
    if name == "iris23": X, y = claims.load("iris"); m = y > 0; return X[m], y[m] - 1
    if name == "wine12": X, y = claims.load("wine"); m = y < 2; return X[m], y[m]
    return claims.load(name)
SEARCH = [(2, "full"), (1, "full"), (3, "full"), (2, "linear"), (1, "linear"), (3, "linear")]
def one(ds, f, tr, te, X, y):
    out = []; inner = list(StratifiedKFold(3, shuffle=True, random_state=1000 + f).split(tr, y[tr]))
    for leak in (1, 0):
        Z = prep(("pca", 4, 0, np.pi), X, y, np.arange(len(y)) if leak else tr)
        g0 = qk.gamma_scale(Z[tr]); D2 = qk.sqd(Z); c = {}
        for g in (0, 1): c[g] = select(GM if g else [1.0], lambda s: np.exp(-s * g0 * D2), y, tr, te, inner)[0]
        for fam in ("z", "zz", "zzz"):
            circ = SEARCH[:3] if fam == "z" else SEARCH
            for a in (0, 1):
                for b in (0, 1):
                    cand = [(p, w) for w in (CQ if b else [1.0]) for p in (circ if a else circ[:1])]
                    q = select(cand, lambda s: qk.qkernel(s[1] * Z, fam, s[0][1], s[0][0]), y, tr, te, inner)
                    out.append(dict(data=ds, enc=fam, fold=f, leak=leak, search=a, width=b, q=q[0], q_c=q[1][1], c0=c[0], c1=c[1]))
    return out
if __name__ == "__main__":
    out = sys.argv[1]; mx = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for ds in ("iris23", "wine12", "digits49", "wdbc"):
        t = time.time(); X, y = task(ds); S = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2026).split(X, y))[:mx]
        r = Parallel(n_jobs=-1)(delayed(one)(ds, f, tr, te, X, y) for f, (tr, te) in enumerate(S))
        pd.DataFrame([x for q in r for x in q]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print("causes", ds, len(y), "%.0fs" % (time.time() - t), flush=True)
