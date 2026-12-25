"""Numerical checks of Eq. (3), the closed form of the cosine circuit, the closed-form median rule, and the effective width of every claim."""
import sys, os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import qk, claims
from run_claims import prep, data
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); out = os.path.join(R, "tables"); os.makedirs(out, exist_ok=True)
def bracket(D, fam, ent):
    n = D.shape[1]; m = (D ** 2).sum(1)
    if fam in ("zz", "zzz"): m = m + np.pi ** 2 * sum((D[:, i] + D[:, j]) ** 2 for i, j in qk._pairs(n, ent))
    if fam == "zzz": m = m + np.pi ** 4 * sum((D[:, i] + D[:, j] + D[:, k]) ** 2 for i, j, k in qk._triples(n, ent))
    return m
rng = np.random.RandomState(0); err = {}
for n in (2, 3, 4, 6, 8):
    X = rng.uniform(0, np.pi, (40, n)); iu = np.triu_indices(40, 1); D = (X[:, None] - X[None])[iu]
    for fam, ent in (("z", "full"), ("zz", "linear"), ("zz", "full"), ("zzz", "linear"), ("zzz", "full")):
        if fam == "zzz" and n < 3: continue
        k = qk.qkernel(1e-4 * X, fam, ent, 1)[iu]; e = np.abs(-np.log(k) / 1e-8 / bracket(D, fam, ent) - 1).max(); err[fam, ent] = max(err.get((fam, ent), 0), e)
print("Eq. (3), largest relative error at c = 1e-4:", {" ".join(k): "%.1e" % v for k, v in err.items()})
X = rng.uniform(-1, 1, (200, 2)); f = np.pi * np.cos(X[:, 0]) * np.cos(X[:, 1]); K = qk.qkernel(X, "ranga")
print("cosine circuit, 2 qubits: k = 5/8 + 3/8 cos(4 dphi), max error %.1e; sign flip changes k by at most %.1e" % (np.abs(K - (5 / 8 + 3 / 8 * np.cos(4 * (f[:, None] - f[None])))).max(), np.abs(qk.qkernel(np.vstack([X, X * [-1, 1]]), "ranga")[:200, 200:] - K).max()))
X = rng.uniform(-1, 1, (60, 4)); S = X * rng.choice([-1, 1], (60, 4)); print("cosine circuit, 4 qubits: random sign flips change k by at most %.1e" % np.abs(qk.qkernel(np.vstack([X, S]), "ranga")[:60, 60:] - qk.qkernel(X, "ranga")).max())
F = pd.read_csv(os.path.join(R, "claims_folds.csv")); T = pd.read_csv(os.path.join(out, "claims_tests.csv")).set_index(["id", "arm"]); rows = []
for c in claims.MAIN:
    if c["id"] not in set(F.id): continue
    X, y, _ = data(c); Z = prep(c["prep"], X, np.asarray(y), np.arange(len(y))); Z = Z[np.random.RandomState(0).choice(len(Z), min(300, len(Z)), replace=False)]; iu = np.triu_indices(len(Z), 1)
    L = int(F[F.id == c["id"]].q_D_reps.mode()[0]); k0 = qk.qkernel(1e-3 * Z, c["fam"], c["ent"], L)[iu]; s = np.sqrt((1 - k0).mean()) / 1e-3
    r = dict(id=c["id"], enc=c["enc"], qubits=Z.shape[1], layers=L, s_at_1=s if c["fam"] != "ranga" else np.nan, s_rbf_default=np.sqrt(qk.gamma_scale(Z) * qk.sqd(Z)[iu].mean()), overlap_at_1=np.median(qk.qkernel(Z, c["fam"], c["ent"], L)[iu]), gap_default=100 * T.loc[(c["id"], "D"), "mean"], gap_tuned=100 * T.loc[(c["id"], "T"), "mean"], verdict_default=T.loc[(c["id"], "D"), "verdict"])
    if L == 1 and c["fam"] != "ranga": q = np.median(bracket((Z[:, None] - Z[None])[iu], c["fam"], c["ent"])); r["c_closed"] = np.sqrt(np.log(2) / q); r["c_numeric"] = qk.match_c(Z, c["fam"], c["ent"], 1); r["overlap_closed"] = np.median(qk.qkernel(r["c_closed"] * Z, c["fam"], c["ent"], 1)[iu])
    rows.append(r)
W = pd.DataFrame(rows); W.to_csv(os.path.join(out, "claims_width.csv"), index=False); pd.set_option("display.width", 200, "display.max_columns", 30); print(W.round(3).to_string())
u = W.dropna(subset=["s_at_1"]); print("rank correlation of effective width and default gap: %.2f (n = %d)" % (u.s_at_1.corr(u.gap_default, method="spearman"), len(u)))
print("effective width of the RBF default (gamma = 'scale'): %.2f to %.2f over %d claims; of the quantum default: %.2f to %.1f over %d claims" % (W.s_rbf_default.min(), W.s_rbf_default.max(), len(W), u.s_at_1.min(), u.s_at_1.max(), len(u)))
