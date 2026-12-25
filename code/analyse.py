"""Turn the fold-level results into the tables and numbers quoted in the paper. Usage: analyse.py [results_dir]"""
import sys, os, json, numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import claims
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RHO, MARGIN = 0.25, 0.05
NTEST = {"R1": 30, "R2": 30, "R3": 30, "R4": 36, "R5": 36, "R6": 36, "R7": 30, "R8": 30, "R9": 30, "Y1": 114, "Y2": 114,
         "A1": 61, "A2": 848, "A3": 205, "A4": 43, "A5": 423, "A6": 885}   # size of the published test split (20 % of n)

def nb(d):
    """Nadeau-Bengio corrected mean, standard error, two-sided p, 95 % and 90 % limits, TOST p."""
    d = np.asarray(d, float); J = len(d); m = d.mean(); se = np.sqrt(d.var(ddof=1) * (1 / J + RHO)); df = J - 1
    if se == 0: return dict(mean=m, se=0.0, p=1.0 if m == 0 else 0.0, lo=m, hi=m, lo90=m, hi90=m, p_eq=0.0 if abs(m) < MARGIN else 1.0)
    t95, t90 = stats.t.ppf(.975, df), stats.t.ppf(.95, df)
    return dict(mean=m, se=se, p=2 * stats.t.sf(abs(m) / se, df), lo=m - t95 * se, hi=m + t95 * se, lo90=m - t90 * se, hi90=m + t90 * se,
                p_eq=max(stats.t.sf((m + MARGIN) / se, df), stats.t.sf((MARGIN - m) / se, df)))
def pubv(c):
    d = round(c["pub_q"] - c["pub_c"], 4); return "tie" if abs(d) < 0.01 else ("quantum" if d > 0 else "classical")
def verdict(r):
    if r["p_holm"] < .05: return "quantum better" if r["mean"] > 0 else "classical better"
    return "equivalent" if r["p_eq_holm"] < .05 else "inconclusive"

def claims_table(f, cl):
    rows = []
    for c in cl:
        g = f[f.id == c["id"]]
        if not len(g): continue
        for arm, q, k in (("D", "q_D", "c_D"), ("H", "q_H", "c_D"), ("T", "q_T", "c_T")):
            r = nb(g[q] - g[k]); r.update(id=c["id"], arm=arm, svm=g[k].mean(), qsvm=g[q].mean(), J=len(g), published=pubv(c), pub_c=c["pub_c"], pub_q=c["pub_q"],
                                           paper=c["paper"], data=c["data"], enc=c["enc"], split_quantum=(g[q] > g[k]).mean(), split_tie=(g[q] == g[k]).mean(),
                                           c=1.0 if arm == "D" else g["q_%s_c" % arm].median(), overlap=g["ov_" + arm].median())
            rows.append(r)
    t = pd.DataFrame(rows)
    for a in t.arm.unique():
        m = t.arm == a
        t.loc[m, "p_holm"] = multipletests(t.loc[m, "p"], method="holm")[1]; t.loc[m, "p_eq_holm"] = multipletests(t.loc[m, "p_eq"], method="holm")[1]
    t["verdict"] = t.apply(verdict, axis=1); return t

if __name__ == "__main__":
    out = os.path.join(R, "tables"); os.makedirs(out, exist_ok=True); N = {}
    f = pd.read_csv(os.path.join(R, "claims_folds.csv")); T = claims_table(f, claims.MAIN); T.to_csv(os.path.join(out, "claims_tests.csv"), index=False)
    w = T.pivot(index="id", columns="arm", values=["mean", "lo", "hi", "verdict", "qsvm", "svm", "c"]); order = [c["id"] for c in claims.MAIN if c["id"] in set(T.id)]
    pd.set_option("display.width", 250, "display.max_columns", 40)
    base = T[T.arm == "D"].set_index("id").loc[order]
    S = pd.DataFrame({"data": base.data, "enc": base.enc, "pub_c": base.pub_c, "pub_q": base.pub_q, "pub": base.published, "svm_D": base.svm, "qsvm_D": base.qsvm})
    for a in "DHT": S["d_" + a] = w["mean"][a]; S["ci_" + a] = ["[%.3f, %.3f]" % (w["lo"][a][i], w["hi"][a][i]) for i in S.index]; S["v_" + a] = w["verdict"][a]
    S["c_H"], S["c_T"] = w["c"]["H"], w["c"]["T"]; print(S.round(3).to_string())
    for a in "DHT": print("\nPublished verdict (rows) against arm", a); print(pd.crosstab(S["pub"], S["v_" + a]))
    print("\nmean absolute gap:", {a: round(T[T.arm == a]["mean"].abs().mean(), 4) for a in "DHT"}, " median:", {a: round(T[T.arm == a]["mean"].abs().median(), 4) for a in "DHT"})
    g = f.groupby("id")[["c_D", "c_T", "q_D", "q_H", "q_T"]].mean().loc[order]
    print("gain from tuning, quantum: mean %.4f max %.4f; RBF: mean %.4f max %.4f" % ((g.q_T - g.q_D).mean(), (g.q_T - g.q_D).max(), (g.c_T - g.c_D).mean(), (g.c_T - g.c_D).max()))
    print("reproduction error |ours - published|: SVM mean %.3f, QSVM default mean %.3f, QSVM tuned mean %.3f" % ((base.svm - base.pub_c).abs().mean(), (base.qsvm - base.pub_q).abs().mean(), (T[T.arm == "T"].set_index("id").loc[order].qsvm - base.pub_q).abs().mean()))
    n = pd.Series({i: (S.pub_q[i] - S.pub_c[i]) * NTEST[i] for i in S.index if i in NTEST}); print("published difference in test samples:", n.round(1).to_dict())
    print("single 80/20 splits where QSVM wins / ties, arm D:", T[T.arm == "D"].set_index("id")[["split_quantum", "split_tie"]].loc[order].round(2).T.to_string())
