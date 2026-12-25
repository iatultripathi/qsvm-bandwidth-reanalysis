"""Finite-shot check: overlaps replaced by binomial estimates before model selection and testing."""
import sys, os, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
import qk, claims
from run_claims import prep, select, CQ, data
def one(c, f, tr, te, X, y):
    Z = prep(c["prep"], X, y, tr); inner = list(StratifiedKFold(3, shuffle=True, random_state=1000 + f).split(tr, y[tr])); p = c["reps"][0]; out = []
    h = qk.match_c(Z[tr], c["fam"], c["ent"], p)
    for shots in (128, 1024, 8192, 0):
        def kern(s):
            K = qk.qkernel(s * Z, c["fam"], c["ent"], p)
            if not shots: return K
            rng = np.random.RandomState(int(1e6 * s) % 2**31 + f); E = np.triu(rng.binomial(shots, np.clip(K, 0, 1)) / shots, 1); E = E + E.T; np.fill_diagonal(E, 1); return E
        for arm, cand in (("D", [1.0]), ("H", [h]), ("T", CQ)):
            a, s, _ = select(cand, kern, y, tr, te, inner); out.append(dict(id=c["id"], fold=f, shots=shots, arm=arm, acc=a, c=s))
    return out
if __name__ == "__main__":
    out = sys.argv[1]
    for c in [c for c in claims.MAIN if c["id"] in ("N5", "R1", "R4", "Y2")]:
        X, y, _ = data(c); S = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=2026).split(X, y)
        r = Parallel(n_jobs=-1)(delayed(one)(c, f, tr, te, X, y) for f, (tr, te) in enumerate(S))
        d = pd.DataFrame([x for q in r for x in q]); d.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(c["id"], d.groupby(["shots", "arm"]).acc.mean().unstack().round(3), flush=True)
