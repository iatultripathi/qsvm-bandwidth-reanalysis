"""Overlap statistics and accuracy against bandwidth, qubit number and circuit depth."""
import sys, os, time, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, train_test_split
import qk
from run_claims import prep, select
from run_causes import task
ENC = [("z", "full"), ("zz", "linear"), ("zz", "full"), ("zzz", "linear")]
CG = 2.0 ** np.arange(-8, 2)
def one(ds, n, f, tr, te, X, y):
    Z = prep(("pca", n, 0, np.pi), X, y, tr); inner = list(StratifiedKFold(3, shuffle=True, random_state=f).split(tr, y[tr])); out = []
    iu = np.triu_indices(len(tr), 1); same = (y[tr][:, None] == y[tr][None])[iu]
    g0 = qk.gamma_scale(Z[tr]); D2 = qk.sqd(Z); rbf = select([1.0], lambda s: np.exp(-g0 * D2), y, tr, te, inner)[0]
    for fam, ent in ENC:
        if fam == "zzz" and n < 3: continue
        for reps in (1, 2, 3):
            m0 = (1 - qk.qkernel(1e-3 * Z[tr], fam, ent, reps)[iu]).mean() / 1e-6         # local metric: mean of -ln k / c^2
            for c in CG:
                K = qk.qkernel(c * Z, fam, ent, reps); k = K[np.ix_(tr, tr)][iu]
                acc = select([0], lambda s: K, y, tr, te, inner)[0]
                out.append(dict(data=ds, n=n, enc=fam + "_" + ent if fam != "z" else "z", reps=reps, c=c, fold=f, acc=acc, rbf=rbf,
                    med=np.median(k), mean=k.mean(), sd=k.std(), same=k[same].mean(), diff=k[~same].mean(), metric=m0))
    return out
if __name__ == "__main__":
    out = sys.argv[1]; ns = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2, 4, 6, 8, 10, 12]
    for ds in ("wdbc", "digits49"):
        X, y = task(ds); i, _ = train_test_split(np.arange(len(y)), train_size=300, stratify=y, random_state=0); X, y = X[i], y[i]
        S = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=7).split(X, y))
        for n in ns:
            t = time.time(); r = Parallel(n_jobs=-1)(delayed(one)(ds, n, f, tr, te, X, y) for f, (tr, te) in enumerate(S))
            pd.DataFrame([x for q in r for x in q]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print("mech", ds, n, "%.0fs" % (time.time() - t), flush=True)
