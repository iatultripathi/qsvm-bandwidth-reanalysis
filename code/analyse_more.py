"""Tables for the exploratory experiments: cause breakdown, mechanism, sweep, sensitivity checks, small samples, finite shots."""
import sys, os, numpy as np, pandas as pd
from scipy import stats
import claims
from analyse import nb, pubv
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
out = os.path.join(R, "tables"); os.makedirs(out, exist_ok=True); has = lambda f: os.path.exists(os.path.join(R, f)); rd = lambda f: pd.read_csv(os.path.join(R, f))
pd.set_option("display.width", 220, "display.max_columns", 40)

if has("causes_folds.csv"):
    d = rd("causes_folds.csv"); d = pd.concat([d.assign(rbf=k, gap=100 * (d.q - d["c%d" % k])) for k in (0, 1)]); d["enc"] = d.enc.str.upper(); rows = []
    for name, col in (("Preprocessing on all data", "leak"), ("Circuit searched", "search"), ("RBF width tuned", "rbf"), ("Quantum width tuned", "width")):
        for e, g in d.groupby("enc"):
            est = []
            for ds, h in g.groupby("data"):
                p = h.groupby(["fold", col]).gap.mean().unstack(); r = nb((p[1] - p[0]).values); est.append((r["mean"], r["se"]))
            m = np.mean([a for a, _ in est]); se = np.sqrt(sum(b * b for _, b in est)) / len(est); t = stats.t.ppf(.975, 49)
            rows.append(dict(factor=name, enc=e, effect=m, lo=m - t * se, hi=m + t * se, min_task=min(a for a, _ in est), max_task=max(a for a, _ in est)))
    C = pd.DataFrame(rows); C.to_csv(os.path.join(out, "causes_effects.csv"), index=False); print("CAUSES: main effect on the gap (points)\n", C.round(2).to_string())
    cells, inter = [], []; z = d[(d.leak == 0) & (d.rbf == 1)]
    def pool(est): m = np.mean([a for a, _ in est]); se = np.sqrt(sum(b * b for _, b in est)) / len(est); t = stats.t.ppf(.975, 49); return dict(gap=m, lo=m - t * se, hi=m + t * se)
    for (e, s, w), g in z.groupby(["enc", "search", "width"]):
        est = [(r["mean"], r["se"]) for r in (nb(h.sort_values("fold").gap.values) for _, h in g.groupby("data"))]; cells.append(dict(enc=e, search=s, width=w, **pool(est)))
    for w, g in z.groupby("width"):
        est = [(r["mean"], r["se"]) for r in (nb((q[1] - q[0]).values) for q in (h.pivot(index="fold", columns="search", values="gap") for _, h in g.groupby(["enc", "data"])))]; inter.append(dict(width=w, **pool(est)))
    pd.DataFrame(cells).to_csv(os.path.join(out, "causes_cells.csv"), index=False); pd.DataFrame(inter).to_csv(os.path.join(out, "causes_interaction.csv"), index=False)
    print("\ngap to the tuned RBF by circuit choice and width (in-fold preprocessing)\n", pd.DataFrame(cells).round(2).to_string()); print("effect of the circuit search at each width (all maps and tasks)\n", pd.DataFrame(inter).round(2).to_string())
    b = d[(d.leak == 0) & (d.search == 1) & (d.rbf == 0) & (d.width == 0)].assign(rep=lambda x: x.fold // 5); s = b.groupby(["data", "enc", "rep"]).gap.mean().groupby(["data", "enc"]).agg(["mean", "std", "min", "max"])
    print("\nspread across ten repeats at the default width\n", s.round(2)); print("mean SD across repeats %.2f, largest %.2f" % (s["std"].mean(), s["std"].max()))
    print("\ngap by width, in-fold preprocessing, circuit searched, RBF tuned\n", d[(d.leak == 0) & (d.search == 1) & (d.rbf == 1)].groupby(["enc", "data", "width"]).gap.mean().unstack().round(2))
    a = d[(d.leak == 0) & (d.search == 1) & (d.rbf == 1) & (d.width == 1)]; print("\nQSVM accuracy at tuned width by map\n", (100 * a.groupby(["data", "enc"]).q.mean().unstack()).round(1)); print("chosen reps/width median c:\n", a.groupby(["data", "enc"]).q_c.median().unstack())

if has("mechanism_folds.csv"):
    m = rd("mechanism_folds.csv"); m["s"] = m.c * np.sqrt(m.metric); g = m.groupby(["data", "enc", "n", "reps", "c"])[["acc", "rbf", "med", "mean", "sd", "s", "metric"]].mean().reset_index(); g["gap"] = 100 * (g.acc - g.rbf)
    g = g[~((g.enc == "zz_linear") & (g.n == 2))].copy()                      # with two qubits this is the same circuit as zz_full
    g.to_csv(os.path.join(out, "mechanism_means.csv"), index=False)
    o = g[(g.c == 1) & (g.reps == 1)].groupby(["enc", "n"])[["med", "mean"]].mean().unstack(); print("\nMECHANISM: median and mean overlap at c=1, one layer\n", o.round(4).to_string()); print("floor 2^-n:", {n: round(2. ** -n, 5) for n in (2, 4, 6, 8, 10, 12)})
    z = g[(g.enc == "z") & (g.c == 1)].set_index(["data", "n", "reps"]).metric; a = g[g.c == 1].copy(); a["amp"] = [r.metric / z[(r.data, r.n, r.reps)] for r in a.itertuples()]
    print("\nsquared-distance amplification relative to Z, one layer\n", a[a.reps == 1].groupby(["enc", "n"]).amp.mean().unstack().round(1).to_string()); print("theory ZZ all pairs:", {n: round(1 + np.pi ** 2 * (n - 1), 1) for n in (2, 4, 6, 8, 10, 12)})
    def r2(x, y, k=20):
        b = pd.qcut(x, k, duplicates="drop"); f = pd.Series(y).groupby(np.asarray(b)).transform("mean"); return 1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    for ds, h in list(g.groupby("data")) + [("both", g)]:
        print("variance of the gap explained by one curve (%s): in c %.2f, in s %.2f, in median overlap %.2f" % (ds, r2(np.log(h.c.values), h.gap.values), r2(np.log(h.s.values), h.gap.values), r2(h.med.values, h.gap.values)))
    best = g.loc[g.groupby(["data", "enc", "n", "reps"]).gap.idxmax()]; print("\nbest gap over c: median %.2f, min %.2f, max %.2f; gap at c=1: median %.2f, min %.2f" % (best.gap.median(), best.gap.min(), best.gap.max(), g[g.c == 1].gap.median(), g[g.c == 1].gap.min()))
    b = g.assign(b=np.round(np.log10(g.s) * 4) / 4).groupby("b").gap.agg(["median", "min", "max", "size"]); print(b.round(2).to_string())
    print("settings:", len(g))
    for lo, hi in ((.02, 1), (2.5, 3.5), (8, 12)):
        h = g[(g.s >= lo) & (g.s <= hi)]; print("s in [%g, %g]: %d settings, median gap %.2f, worst %.2f, share losing more than 5 points %.2f" % (lo, hi, len(h), h.gap.median(), h.gap.min(), (h.gap < -5).mean()))

if has("sweep_folds.csv"):
    s = rd("sweep_folds.csv"); g = s.groupby(["id", "c"])[["acc", "rbf", "med"]].mean().reset_index(); g["gap"] = 100 * (g.acc - g.rbf); g.to_csv(os.path.join(out, "sweep_means.csv"), index=False); rows = []
    for c in claims.MAIN:
        h = g[g.id == c["id"]].set_index("c")
        if not len(h): continue
        ok = h.index[h.gap >= h.gap.max() - 1]; near = h.index[(h.acc - c["pub_q"]).abs() <= .02]
        rows.append(dict(id=c["id"], data=c["data"], enc=c["enc"], published=pubv(c), gap_at_1=h.gap[1.0], gap_min=h.gap.min(), gap_max=h.gap.max(), c_best=h.gap.idxmax(), plateau="%.3g-%.3g" % (ok.min(), ok.max()), one_on_plateau=bool(1.0 in ok),
                         pub_q=c["pub_q"], ours_at_1=h.acc[1.0], c_matching="%.3g-%.3g" % (near.min(), near.max()) if len(near) else "none"))
    W = pd.DataFrame(rows); W.to_csv(os.path.join(out, "sweep_summary.csv"), index=False); print("\nSWEEP\n", W.round(3).to_string())
    print("claims that can return both a loss > 1 point and a tie or better by changing c only:", int(((W.gap_min < -1) & (W.gap_max > -1)).sum()), "of", len(W), "| a win > 1 point somewhere:", int((W.gap_max > 1).sum()), "| c = 1 within 1 point of the best:", int(W.one_on_plateau.sum()))

if has("sens_folds.csv") or has("claims_folds.csv"):
    f = pd.concat([rd(x) for x in ("sens_folds.csv", "claims_folds.csv") if has(x)]); rows = []
    for c in claims.SENS + claims.EXTRA + [c for c in claims.MAIN if c["id"] in ("R1", "R2", "R4", "R5", "R7", "R8", "N3", "A3")]:
        g = f[f.id == c["id"]]
        if not len(g): continue
        r = dict(id=c["id"], what=c["paper"], svm_D=g.c_D.mean(), qsvm_D=g.q_D.mean(), svm_T=g.c_T.mean(), qsvm_T=g.q_T.mean())
        for a, q, k in (("D", "q_D", "c_D"), ("H", "q_H", "c_D"), ("T", "q_T", "c_T")): v = nb(g[q] - g[k]); r[a] = "%.1f [%.1f, %.1f]" % (100 * v["mean"], 100 * v["lo"], 100 * v["hi"])
        rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(out, "sensitivity.csv"), index=False); print("\nSENSITIVITY (points, unadjusted 95 % CI)\n", S.round(3).to_string())

if has("small_folds.csv"):
    s = rd("small_folds.csv"); PUB = {(8, "1-v-2"): (97, 99), (8, "1-v-3"): (96, 99), (8, "2-v-3"): (90, 94), (8, "1-v-23"): (90, 93.3), (8, "2-v-13"): (69, 88), (8, "3-v-12"): (92, 96.7), (16, "1-v-23"): (96.3, 97.3), (16, "2-v-13"): (73, 90.7), (16, "3-v-12"): (99, 99.3)}; rows = []
    for (n, t), g in s.groupby(["size", "task"]):
        r = dict(size=n, task=t, pub_svm=PUB[n, t][0], pub_qsvm=PUB[n, t][1])
        for k in ("c_D", "q_D", "q_H", "c_T", "q_T"): r[k] = 100 * g[k].mean()
        for a, q, k in (("dD", "q_D", "c_D"), ("dH", "q_H", "c_D"), ("dT", "q_T", "c_T")): e = 100 * (g[q] - g[k]); r[a] = e.mean(); r[a + "_se"] = e.std() / np.sqrt(len(e))
        rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(os.path.join(out, "small_samples.csv"), index=False); print("\nSMALL SAMPLES (500 draws)\n", S.round(1).to_string())
    S["block"] = np.where(S["size"] == 16, "OvR 16", np.where(S.task.str.len() == 5, "OvO 8", "OvR 8")); print(S.groupby("block")[["pub_svm", "pub_qsvm", "c_D", "q_D", "q_H", "c_T", "q_T"]].mean().round(1))

if has("shots_folds.csv"):
    s = rd("shots_folds.csv"); t = 100 * s.groupby(["id", "arm", "shots"]).acc.mean().unstack(); t.to_csv(os.path.join(out, "shots.csv")); print("\nFINITE SHOTS (0 = exact), accuracy %\n", t.round(1).to_string())

if has("rule_folds.csv"):
    q = rd("rule_folds.csv"); f = rd("claims_folds.csv"); m = q.merge(f, on=["id", "fold"]); rows = []
    for c in claims.MAIN:
        g = m[m.id == c["id"]]
        if not len(g): continue
        v = nb(g.q_V - g.c_D); h = nb(g.q_H - g.c_D); rows.append(dict(id=c["id"], data=c["data"], enc=c["enc"], qsvm=g.q_V.mean(), gap=100 * v["mean"], lo=100 * v["lo"], hi=100 * v["hi"], p_eq=v["p_eq"], c_rule=g.q_V_c.median(), c_median_rule=g.q_H_c.median(), gap_median_rule=100 * h["mean"], gap_default=100 * (g.q_D - g.c_D).mean(), gap_tuned=100 * (g.q_T - g.c_T).mean()))
    V = pd.DataFrame(rows); V.to_csv(os.path.join(out, "variance_rule.csv"), index=False); print("\nVARIANCE RULE (points, unadjusted 95 % CI)\n", V.round(3).to_string())
    print("median |gap| over the %d Z and ZZ claims: default %.2f, variance rule %.2f, median rule %.2f, tuned %.2f; largest |gap| %.1f, %.1f, %.1f, %.1f" % ((len(V),) + tuple(V[k].abs().median() for k in ("gap_default", "gap", "gap_median_rule", "gap_tuned")) + tuple(V[k].abs().max() for k in ("gap_default", "gap", "gap_median_rule", "gap_tuned"))))
    print("equivalent within 5 points (unadjusted):", int((V.p_eq < .05).sum()), "| ratio of the two rules' widths: %.2f to %.2f" % ((V.c_rule / V.c_median_rule).min(), (V.c_rule / V.c_median_rule).max()))
if has("similarity_folds.csv"):
    s = rd("similarity_folds.csv"); e = {c["id"]: c["enc"] for c in claims.MAIN}; s["enc"] = s.id.map(e); g = s.groupby(["id", "enc", "arm"]).similarity.mean().unstack(); g.to_csv(os.path.join(out, "similarity.csv"))
    print("\nSIMILARITY to the nearest RBF kernel (centred alignment)\n", g.round(3).to_string()); print(g.groupby("enc").median().round(3).to_string())
    z = g[g.index.get_level_values("enc") != "Pauli"]; print("Z and ZZ claims, median and range: ", {a: "%.3f [%.3f, %.3f]" % (z[a].median(), z[a].min(), z[a].max()) for a in "DHTV"})
