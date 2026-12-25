"""Re-test every claim in the three width arms. Usage: run_claims.py out.csv [ids|all] [max_folds]"""
import sys, time, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, train_test_split
from sklearn.svm import SVC
import qk, claims
CS = [1, 10, .1, 100, 1000]                                              # order = tie-break (nearest 1 first)
CQ = sorted(2.0 ** np.arange(-7, 3), key=lambda v: (abs(np.log2(v)), v))
GM = sorted(2.0 ** np.arange(-6, 4), key=lambda v: (abs(np.log2(v)), v))

def prep(spec, X, y, tr):
    if spec[0] == "minmax":
        m = np.nanmean(X[tr], 0); X = np.where(np.isnan(X), m, X)
        return MinMaxScaler().fit(X[tr]).transform(X)
    if spec[0] == "kbest":                                                # filter genes by F-test on the training fold, then PCA
        k = np.argsort(-f_classif(X[tr], y[tr])[0])[:spec[1]]; return prep(("pca",) + tuple(spec[2:]), X[:, k], y, tr)
    s = StandardScaler().fit(X[tr]); Z = s.transform(X)
    if spec[0] == "mi":
        k = np.argsort(-mutual_info_classif(Z[tr], y[tr], random_state=0))[:spec[1]]; return Z[:, k]
    if Z.shape[1] > len(tr):                                              # wide data: exact PCA through the SVD
        p = PCA(spec[1], svd_solver="full").fit(Z[tr])
    else: p = PCA(spec[1], random_state=0).fit(Z[tr])
    P = p.transform(Z); return MinMaxScaler((spec[2], spec[3])).fit(P[tr]).transform(P)

warnings.simplefilter("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
def fit(K, y, tr, te, C):
    return SVC(kernel="precomputed", C=C, max_iter=200000).fit(K[np.ix_(tr, tr)], y[tr]).score(K[np.ix_(te, tr)], y[te])

def select(cands, kern, y, tr, te, inner):
    """cands: ordered settings; kern(setting)->Gram matrix. Returns test accuracy, setting, C."""
    best = (-1, None, None)
    for i, s in enumerate(cands):
        K = kern(s)
        for j, C in enumerate(CS):
            m = np.mean([fit(K, y, tr[a], tr[b], C) for a, b in inner])
            if m > best[0] + 1e-12: best = (m, s, C)
    return fit(kern(best[1]), y, tr, te, best[2]), best[1], best[2]

def one(c, f, tr, te, X, y):
    Z = prep(c["prep"], X, y, tr); inner = list(StratifiedKFold(3, shuffle=True, random_state=1000 + f).split(tr, y[tr]))
    g0 = qk.gamma_scale(Z[tr]); D2 = qk.sqd(Z); fam, ent = c["fam"], c["ent"]
    rb = lambda g: np.exp(-g * g0 * D2); qf = lambda s: qk.qkernel(s[1] * Z, fam, ent, s[0])
    r = dict(id=c["id"], fold=f)
    r["c_D"], _, r["c_D_C"] = select([1.0], rb, y, tr, te, inner)
    r["c_T"], r["c_T_g"], r["c_T_C"] = select(GM, rb, y, tr, te, inner)
    r["q_D"], s, r["q_D_C"] = select([(p, 1.0) for p in c["reps"]], qf, y, tr, te, inner); r["q_D_reps"] = s[0]
    H = [(p, qk.match_c(Z[tr], fam, ent, p)) for p in c["reps"]]
    r["q_H"], s, r["q_H_C"] = select(H, qf, y, tr, te, inner); r["q_H_reps"], r["q_H_c"] = s
    r["q_T"], s, r["q_T_C"] = select([(p, b) for b in CQ for p in c["reps"]], qf, y, tr, te, inner); r["q_T_reps"], r["q_T_c"] = s
    iu = np.triu_indices(min(len(tr), 300), 1); t = tr[:300]
    for tag, s in (("D", (r["q_D_reps"], 1.0)), ("H", (r["q_H_reps"], r["q_H_c"])), ("T", s)):
        r["ov_" + tag] = float(np.median(qk.qkernel(s[1] * Z[t], fam, ent, s[0])[iu]))
    r["ov_rbf"] = float(np.median(np.exp(-g0 * qk.sqd(Z[t]))[iu]))
    return r

def data(c):
    X, y = claims.load(c["data"]); y = np.asarray(y); N = len(y)
    if N > 2200:
        i, _ = train_test_split(np.arange(N), train_size=2000, stratify=y, random_state=0); X, y = X[i], y[i]
    return X, y, (10 if len(y) <= 1000 else 5)

if __name__ == "__main__":
    out, ids = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "all"); mx = int(sys.argv[3]) if len(sys.argv) > 3 else None
    allc = claims.MAIN + claims.EXTRA; todo = claims.SENS if ids == "sens" else [c for c in allc if ids == "all" or c["id"] in ids.split(",")]
    todo.sort(key=lambda c: c["id"] in ("A2", "A5", "A6", "A3"))
    for c in todo:
        t = time.time(); X, y, R = data(c)
        S = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=R, random_state=2026).split(X if X.shape[1] < 100 else X[:, :2], y))[:mx]
        res = Parallel(n_jobs=-1)(delayed(one)(c, f, tr, te, X, y) for f, (tr, te) in enumerate(S))
        d = pd.DataFrame(res); d.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(c["id"], c["data"], c["enc"], "n=%d" % len(y), "J=%d" % len(S), "%.0fs" % (time.time() - t),
              d[["c_D", "q_D", "q_H", "c_T", "q_T"]].mean().round(3).to_dict(), "c_H=%.3f c_T=%.3f" % (d.q_H_c.median(), d.q_T_c.median()), flush=True)
