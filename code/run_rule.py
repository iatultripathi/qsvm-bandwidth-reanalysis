"""Exploratory additions (d): the closed-form 'variance rule' for the width, and how close each quantum kernel is to an RBF kernel.
Usage: run_rule.py out_rule.csv out_similarity.csv claims_folds.csv [n_jobs]"""
import sys, os, time, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
import qk, claims
from run_claims import prep, select, data

def mean_bracket(Z, fam, ent):
    """Mean of the bracket in Eq. (3) over all pairs of rows, from the covariance matrix alone (E[(sum_S delta)^2] = 2 Var(sum_S x))."""
    S = np.atleast_2d(np.cov(Z.T)); n = len(S); v = lambda I: S[np.ix_(I, I)].sum(); t = np.trace(S)
    if fam in ("zz", "zzz"): t += np.pi ** 2 * sum(v(p) for p in qk._pairs(n, ent))
    if fam == "zzz": t += np.pi ** 4 * sum(v(p) for p in qk._triples(n, ent))
    return 2 * t
def rule(Z, fam, ent, reps):
    """Width at which the effective width s equals sqrt(2), the value that gamma = 'scale' gives an RBF kernel on standardised data."""
    if reps == 1: return np.sqrt(2 / mean_bracket(Z, fam, ent))
    Z = Z[:200]; k = qk.qkernel(1e-3 * Z, fam, ent, reps)[np.triu_indices(len(Z), 1)]; return np.sqrt(2 / ((1 - k).mean() / 1e-6))
def centre(K): return K - K.mean(0) - K.mean(1)[:, None] + K.mean()
def nearest_rbf(K, D2, g0):
    a = centre(K); a = a / np.linalg.norm(a); best = (-1, None)
    for m in 2.0 ** np.arange(-8, 8.01, .5):
        b = centre(np.exp(-m * g0 * D2)); s = float((a * b).sum() / np.linalg.norm(b))
        if s > best[0]: best = (s, m)
    return best
def one(c, f, tr, te, X, y, r):
    Z = prep(c["prep"], X, y, tr); fam, ent = c["fam"], c["ent"]; o, sim = None, []
    if fam != "ranga":
        inner = list(StratifiedKFold(3, shuffle=True, random_state=1000 + f).split(tr, y[tr])); W = [(p, rule(Z[tr], fam, ent, p)) for p in c["reps"]]
        a, s, C = select(W, lambda s: qk.qkernel(s[1] * Z, fam, ent, s[0]), y, tr, te, inner); o = dict(id=c["id"], fold=f, q_V=a, q_V_reps=s[0], q_V_c=s[1], q_V_C=C)
    if f < 10:
        t = tr[:300]; D2 = qk.sqd(Z[t]); g0 = qk.gamma_scale(Z[tr]); arms = [("D", r.q_D_reps, 1.0), ("H", r.q_H_reps, r.q_H_c), ("T", r.q_T_reps, r.q_T_c)] + ([("V", o["q_V_reps"], o["q_V_c"])] if o else [])
        for a, p, w in arms:
            s, m = nearest_rbf(qk.qkernel(w * Z[t], fam, ent, int(p)), D2, g0); sim.append(dict(id=c["id"], fold=f, arm=a, c=w, similarity=s, gamma_mult=m))
    return o, sim
if __name__ == "__main__":
    F = pd.read_csv(sys.argv[3]).set_index(["id", "fold"]); nj = int(sys.argv[4]) if len(sys.argv) > 4 else -1; R1, R2 = [], []
    for c in sorted(claims.MAIN, key=lambda c: c["id"] in ("A2", "A5", "A6", "A3")):
        t0 = time.time(); X, y, R = data(c); S = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=R, random_state=2026).split(X if X.shape[1] < 100 else X[:, :2], y))
        r = Parallel(n_jobs=nj)(delayed(one)(c, f, tr, te, X, y, F.loc[(c["id"], f)]) for f, (tr, te) in enumerate(S))
        R1 += [a for a, _ in r if a]; R2 += [q for _, s in r for q in s]; pd.DataFrame(R1).to_csv(sys.argv[1], index=False); pd.DataFrame(R2).to_csv(sys.argv[2], index=False)
        v = [a["q_V"] for a, _ in r if a]; print("rule", c["id"], "%.0fs" % (time.time() - t0), "acc %.3f c %.3f" % (np.mean(v), np.median([a["q_V_c"] for a, _ in r if a])) if v else "", flush=True)
