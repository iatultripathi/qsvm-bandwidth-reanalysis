"""How close the one-layer Z and ZZ kernels are to the Gaussian kernel of Eq. (3), at each width setting.
Usage: run_surrogate.py out.csv claims_folds.csv rule_folds.csv"""
import sys, numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
import qk, claims
from run_claims import prep, data
from run_rule import centre
def bracket(Z, fam, ent):
    """The bracket of Eq. (3) for every pair of rows."""
    U = [Z[:, [i]] for i in range(Z.shape[1])]; M = sum(qk.sqd(u) for u in U)
    if fam == "zz": M = M + np.pi ** 2 * sum(qk.sqd(Z[:, [i]] + Z[:, [j]]) for i, j in qk._pairs(Z.shape[1], ent))
    return M
if __name__ == "__main__":
    F = pd.read_csv(sys.argv[2]).set_index(["id", "fold"]); V = pd.read_csv(sys.argv[3]).set_index(["id", "fold"]); rows = []
    for c in claims.MAIN:
        if c["fam"] == "ranga" or c["reps"] != [1]: continue
        X, y, R = data(c)
        for f, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=2026).split(X, y)):
            Z = prep(c["prep"], X, y, tr)[tr][:300]; B = bracket(Z, c["fam"], c["ent"]); r = F.loc[(c["id"], f)]; iu = np.triu_indices(len(Z), 1)
            for a, w in (("D", 1.0), ("H", r.q_H_c), ("T", r.q_T_c), ("V", V.loc[(c["id"], f)].q_V_c)):
                K, G = qk.qkernel(w * Z, c["fam"], c["ent"], 1), np.exp(-w * w * B); p, q = centre(K), centre(G)
                rows.append(dict(id=c["id"], fold=f, arm=a, c=w, alignment=(p * q).sum() / np.linalg.norm(p) / np.linalg.norm(q), max_diff=np.abs(K - G).max(), mean_diff=np.abs(K - G)[iu].mean()))
    d = pd.DataFrame(rows); d.to_csv(sys.argv[1], index=False)
    for k in ("alignment", "mean_diff", "max_diff"): print(k); print(d.groupby(["id", "arm"])[k].mean().unstack()[list("DVHT")].round(4).to_string())
