"""Figures of the paper. Usage: figures.py [results_dir] [out_dir]. Plain matplotlib."""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import claims
INK, GREY, BAND = "#222222", "#8a8a8a", "#ececec"
RED, BLUE, LIGHT = "#b5442b", "#1f5fa8", "#5a8fc6"
MAP = {"Z": ("#4c4c4c", "-", "o"), "ZZ, neighbours": ("#2f8f83", "--", "s"), "ZZ, all pairs": ("#1f5fa8", "-", "^"), "ZZZ, neighbours": ("#b5442b", "-.", "D")}
NAME = {"pima": "Diabetes", "wine": "Wine", "prostate": "Prostate", "wdbc": "Breast cancer", "iris": "Iris", "cleveland": "Cleveland", "framingham": "Framingham",
        "chsl": "CHSL", "glass": "Glass", "obesity": "Obesity", "academic": "Academic"}
def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left", "axes.linewidth": 0.7, "xtick.major.width": .7, "ytick.major.width": .7})
def label(c):
    n = {"pca": lambda p: p[1], "mi": lambda p: p[1], "minmax": lambda p: {"A1": 13, "A2": 4, "A3": 13, "A4": 9, "A5": 5, "A6": 7}[c["id"]]}[c["prep"][0]](c["prep"])
    return "%s  %s, %s, %d qubits" % (c["id"], NAME[c["data"]], c["enc"], n), n

def fig_claims(R):
    T = pd.read_csv(os.path.join(R, "tables", "claims_tests.csv")); ids = [c["id"] for c in claims.MAIN if c["id"] in set(T.id)]
    y, pos, last = {}, 0, None
    for c in claims.MAIN:
        if c["id"] not in ids: continue
        if last and c["paper"] != last: pos += .8
        y[c["id"]] = pos; pos += 1; last = c["paper"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 6.2), sharey=True, sharex=True, gridspec_kw=dict(wspace=.05))
    for a in ax:
        a.axvspan(-5, 5, color=BAND, zorder=0, lw=0); a.axvline(0, color=GREY, lw=.8, zorder=1)
        a.set_xlabel("QSVM minus SVM accuracy (points)")
    def draw(a, arm, col, mk, dy, ci=True, ms=5):
        for _, r in T[T.arm == arm].iterrows():
            Y = y[r.id] + dy
            if ci: a.plot([100 * r.lo, 100 * r.hi], [Y, Y], color=col, lw=1.3, zorder=2, solid_capstyle="butt")
            a.plot(100 * r["mean"], Y, mk, ms=ms, mec=col, mfc=col if r.verdict == "classical better" else "white", mew=1.1, zorder=3)
    for c in claims.MAIN:
        if c["id"] in y: ax[0].plot(100 * (c["pub_q"] - c["pub_c"]), y[c["id"]] - .22, "x", ms=5, mec=INK, mew=1.2, zorder=4)
    draw(ax[0], "D", RED, "o", .15); draw(ax[1], "H", LIGHT, "^", -.2, ms=4.5); draw(ax[1], "T", BLUE, "s", .18)
    ax[0].set_yticks([y[i] for i in ids]); ax[0].set_yticklabels([label(c)[0] for c in claims.MAIN if c["id"] in y]); ax[0].invert_yaxis(); ax[0].tick_params(axis="y", length=0)
    ax[1].tick_params(axis="y", length=0); ax[0].set_xlim(-70, 20)
    ax[0].set_title("Published width"); ax[1].set_title("Width set by rule or tuned")
    from matplotlib.lines import Line2D
    H = lambda m, c, f, t, ls="": Line2D([], [], marker=m, color=c, mfc=f, mec=c, ls=ls, ms=5, lw=1.3, label=t)
    fig.legend(handles=[H("x", INK, INK, "Published"), H("o", RED, "white", "Re-test, published width", "-"), H("^", LIGHT, "white", "Median rule", "-"), H("s", BLUE, "white", "Tuned", "-"),
                        H("o", GREY, GREY, "Filled: SVM significantly better")], loc="upper center", bbox_to_anchor=(.45, .035), ncol=5, columnspacing=1.2, handletextpad=.5)
    return fig

def fig_sweep(R):
    s = pd.read_csv(os.path.join(R, "sweep_folds.csv")); s["d"] = 100 * (s.acc - s.rbf); T = pd.read_csv(os.path.join(R, "tables", "claims_tests.csv"))
    fam = {"z": 0, "zz": 1, "ranga": 2}; C = sorted([c for c in claims.MAIN if c["id"] in set(s.id)], key=lambda c: (fam[c["fam"]], label(c)[1], c["id"]))
    M = s.groupby(["id", "c"]).d.mean().unstack().loc[[c["id"] for c in C]]; cs = M.columns.values
    fig, ax = plt.subplots(figsize=(6.65, 5.4)); cm = matplotlib.colormaps["RdBu"]
    im = ax.imshow(M.values, aspect="auto", cmap=cm, vmin=-40, vmax=40, interpolation="nearest")
    ax.set_yticks(range(len(C))); ax.set_yticklabels([label(c)[0] for c in C]); ax.tick_params(length=0)
    k = np.arange(0, len(cs), 2); ax.set_xticks(k); ax.set_xticklabels([("1/%d" % round(1 / v)) if v < 1 else "%g" % v for v in cs[k]]); ax.set_xlabel("Bandwidth c (1 = published width)")
    x = lambda v: np.interp(np.log2(v), np.log2(cs), np.arange(len(cs)))
    ax.axvline(x(1), color=INK, lw=1, label="Published width (c = 1)"); g = T.set_index(["id", "arm"]).c
    for r, c in enumerate(C):
        ax.plot(x(min(g[c["id"], "H"], 4)), r, "^", ms=5, mec="black", mfc="white", mew=.9, ls="none", label="Median rule" if r == 0 else None)
    for b in np.where(np.diff([fam[c["fam"]] for c in C]))[0]: ax.axhline(b + .5, color="white", lw=3)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, borderaxespad=.3)
    cb = fig.colorbar(im, ax=ax, pad=.02, fraction=.045, extend="min"); cb.set_label("QSVM minus SVM accuracy (points)"); cb.outline.set_visible(False)
    for sp in ax.spines.values(): sp.set_visible(False)
    return fig

ENCN = {"z": "Z", "zz_linear": "ZZ, neighbours", "zz_full": "ZZ, all pairs", "zzz_linear": "ZZZ, neighbours"}
def fig_mech(R):
    m = pd.read_csv(os.path.join(R, "mechanism_folds.csv")); m["map"] = m.enc.map(ENCN); m["s"] = m.c * np.sqrt(m.metric)
    g = m.groupby(["data", "map", "n", "reps", "c"])[["acc", "rbf", "med", "s"]].mean().reset_index()
    W = pd.read_csv(os.path.join(R, "tables", "claims_width.csv")); P = W.dropna(subset=["s_at_1"]); lo, hi = W.s_rbf_default.min(), W.s_rbf_default.max()
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.8)); ax = ax.ravel(); D = "digits49"; TXT = "#5e5e5e"
    o = g[(g.c == 1) & (g.reps == 1)].groupby(["map", "n"]).med.mean()
    for k, (col, ls, mk) in MAP.items():
        v = o[k]; ax[0].plot(v.index, v.values, ls=ls, marker=mk, color=col, ms=4.5, lw=1.4, label=k)
    n = np.arange(2, 13); ax[0].plot(n, .693 / 2. ** n, color=GREY, lw=1, ls=":", label="Random states")
    ax[0].set_yscale("log"); ax[0].set_xlabel("Qubits"); ax[0].set_ylabel("Median overlap at c = 1"); ax[0].set_xticks(range(2, 13, 2)); ax[0].set_ylim(3e-5, 1)
    q = g[(g.data == D) & (g.n == 8) & (g.reps == 1)]
    for k, (col, ls, mk) in MAP.items():
        v = q[q["map"] == k]; ax[1].plot(v.c, 100 * v.acc, ls=ls, marker=mk, color=col, ms=4, lw=1.3); ax[2].plot(v.s, 100 * v.acc, ls=ls, marker=mk, color=col, ms=4, lw=1.3)
    for a, t in ((ax[1], "Bandwidth c"), (ax[2], "Typical separation s (kernel widths)")):
        a.set_xscale("log"); a.set_xlabel(t); a.set_ylabel("Accuracy (%)"); a.axhline(100 * q.rbf.mean(), color="#b5b5b5", lw=1, zorder=0); a.set_ylim(45, 104)
    ax[1].text(.02, 100 * q.rbf.mean() + 1, "RBF, default width", transform=ax[1].get_yaxis_transform(), color=TXT, fontsize=8, va="bottom")
    for a in (ax[2], ax[3]): a.axvspan(lo, hi, color="#d9d9d9", lw=0, zorder=0)
    ax[2].text(lo * .85, 49, "RBF\ndefault", color=TXT, fontsize=8, ha="right", va="center")
    z = g[~((g["map"] == "ZZ, neighbours") & (g.n == 2))].copy(); z["gap"] = 100 * (z.acc - z.rbf)
    for k, (col, ls, mk) in MAP.items():
        v = z[z["map"] == k]; ax[3].plot(v.s, v.gap, mk, ms=2.4, mec="none", mfc=col, alpha=.35, zorder=1)
    b = z.assign(b=np.round(np.log10(z.s) * 4) / 4).groupby("b").gap.agg(["median", "size"]); b = b[b["size"] >= 10]["median"]; ax[3].plot(10 ** b.index, b.values, color=INK, lw=1.8, zorder=3, label="Median of all settings")
    ax[3].plot(P.s_at_1, P.gap_default, "o", ms=5, mfc="white", mec=INK, mew=1.1, zorder=4, label="Published claims at c = 1")
    ax[3].axhline(0, color="#b5b5b5", lw=1, zorder=0); ax[3].set_xscale("log"); ax[3].set_xlabel("Typical separation s (kernel widths)"); ax[3].set_ylabel("QSVM minus RBF accuracy (points)"); ax[3].set_ylim(-60, 6)
    ax[3].legend(loc="lower left", handletextpad=.5, borderaxespad=.3, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    for a, l in zip(ax, "abcd"): a.text(-.17, 1.03, l, transform=a.transAxes, fontweight="bold", fontsize=11)
    fig.tight_layout(w_pad=2, h_pad=1.6, rect=(0, .05, 1, 1)); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, handlelength=2.6, columnspacing=1.4, bbox_to_anchor=(.52, 0)); return fig

def fig_causes(R):
    t = pd.read_csv(os.path.join(R, "tables", "causes_effects.csv")); F = ["Preprocessing on all data", "RBF width tuned", "Circuit searched", "Quantum width tuned"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(wspace=.28, width_ratios=[1.15, 1])); K = [("Z", "o", "#4c4c4c"), ("ZZ", "^", BLUE), ("ZZZ", "D", RED)]
    for i, f in enumerate(F):
        for j, (e, mk, col) in enumerate(K):
            r = t[(t.factor == f) & (t.enc == e)].iloc[0]; Y = i + (j - 1) * .24
            ax[0].plot([r.lo, r.hi], [Y, Y], color=col, lw=1.4); ax[0].plot(r.effect, Y, mk, color=col, ms=5, label=e if i == 0 else None)
    ax[0].axvline(0, color=GREY, lw=.8, zorder=0); ax[0].set_yticks(range(4)); ax[0].set_yticklabels(F); ax[0].invert_yaxis(); ax[0].tick_params(axis="y", length=0)
    ax[0].set_xlabel("Change in QSVM minus SVM\naccuracy (points)"); ax[0].legend(title="Feature map", loc="upper right", bbox_to_anchor=(1.02, .8), alignment="left")
    c = pd.read_csv(os.path.join(R, "tables", "causes_cells.csv")); S = [(0, 0, "o", RED, "white", "Default width, fixed circuit"), (1, 0, "o", RED, RED, "Default width, circuit searched"), (0, 1, "s", BLUE, "white", "Tuned width, fixed circuit"), (1, 1, "s", BLUE, BLUE, "Tuned width, circuit searched")]
    for k, (s, w, mk, col, fc, lab) in enumerate(S):
        for i, (e, _, _) in enumerate(K):
            r = c[(c.enc == e) & (c.search == s) & (c.width == w)].iloc[0]; Y = i + (k - 1.5) * .17
            ax[1].plot([r.lo, r.hi], [Y, Y], color=col, lw=1.4, zorder=2); ax[1].plot(r.gap, Y, mk, mec=col, mfc=fc, ms=5, mew=1.1, zorder=3, label=lab if i == 0 else None)
    ax[1].axvline(0, color=GREY, lw=.8, zorder=0); ax[1].set_yticks(range(3)); ax[1].set_yticklabels([k[0] for k in K]); ax[1].invert_yaxis(); ax[1].tick_params(axis="y", length=0)
    ax[1].set_ylabel("Feature map"); ax[1].set_xlabel("QSVM minus tuned SVM\naccuracy (points)")
    ax[1].legend(title="Panel b", loc="upper right", bbox_to_anchor=(1.03, -.3), ncol=2, borderaxespad=0, columnspacing=1.4, alignment="left")
    ax[0].text(-.62, 1.03, "a", transform=ax[0].transAxes, fontweight="bold", fontsize=11); ax[1].text(-.17, 1.03, "b", transform=ax[1].transAxes, fontweight="bold", fontsize=11)
    return fig

FIGS = {"fig1_claims.png": fig_claims, "fig2_width_sweep.png": fig_sweep, "fig3_mechanism.png": fig_mech, "fig4_causes.png": fig_causes}
if __name__ == "__main__":
    R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, "..", "figures")
    os.makedirs(out, exist_ok=True); style()
    for f, fn in FIGS.items(): g = fn(R); g.savefig(os.path.join(out, f)); plt.close(g); print(f)
