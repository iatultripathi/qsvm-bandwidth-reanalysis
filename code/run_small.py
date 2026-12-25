"""Xu et al. (2026), Table 2: ZZ-map QSVM vs classical SVM on Iris with 8 or 16 training samples."""
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
import qk, claims
from run_claims import select, CQ, GM
X0, Y0 = claims.load("iris")
TASKS = {"1-v-2": (0, 1), "1-v-3": (0, 2), "2-v-3": (1, 2), "1-v-23": 0, "2-v-13": 1, "3-v-12": 2}
def one(name, m, s):
    t = TASKS[name]
    if isinstance(t, tuple): k = np.isin(Y0, t); X, y = X0[k], (Y0[k] == t[0]).astype(int)
    else: X, y = X0, (Y0 == t).astype(int)
    tr, te = train_test_split(np.arange(len(y)), train_size=m, stratify=y, random_state=s)
    Z = MinMaxScaler((-1, 1)).fit(X[tr]).transform(X); inner = list(StratifiedKFold(2, shuffle=True, random_state=s).split(tr, y[tr]))
    g0 = qk.gamma_scale(Z[tr]); D2 = qk.sqd(Z); rb = lambda g: np.exp(-g * g0 * D2); qf = lambda c: qk.qkernel(c * Z, "zz", "full", 2)
    r = dict(task=name, size=m, draw=s); r["c_D"] = select([1.0], rb, y, tr, te, inner)[0]; r["c_T"] = select(GM, rb, y, tr, te, inner)[0]
    r["q_D"] = select([1.0], qf, y, tr, te, inner)[0]; r["q_H"] = select([qk.match_c(Z[tr], "zz", "full", 2)], qf, y, tr, te, inner)[0]
    r["q_T"], r["q_T_c"], _ = select(CQ, qf, y, tr, te, inner); return r
if __name__ == "__main__":
    J = [(t, m, s) for t in TASKS for m in ((8,) if "-v-" in t and len(t) == 5 else (8, 16)) for s in range(int(sys.argv[2]))]
    d = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one)(*j) for j in J)); d.to_csv(sys.argv[1], index=False)
    print(d.groupby(["size", "task"])[["c_D", "q_D", "q_H", "c_T", "q_T"]].mean().round(3))
