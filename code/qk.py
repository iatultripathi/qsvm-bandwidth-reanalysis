"""Fidelity quantum kernels for diagonal ('IQP-type') feature maps, plus RBF helpers. NumPy only."""
import numpy as np
from itertools import combinations

def _pairs(n, ent):
    return [(i, i + 1) for i in range(n - 1)] if ent == "linear" else list(combinations(range(n), 2))
def _triples(n, ent):
    return [(i, i + 1, i + 2) for i in range(n - 2)] if ent == "linear" else list(combinations(range(n), 3))

_cache = {}
def _parity(n, S):
    key = (n, S)
    if key not in _cache:
        b = np.arange(2 ** n)
        p = np.zeros(2 ** n, dtype=np.int64)
        for q in S: p ^= (b >> q) & 1
        _cache[key] = p.astype(float)
    return _cache[key]

def terms(X, fam, ent):
    """(index set, phi) pairs; the circuit applies P(2 phi) to the parity of each index set."""
    n = X.shape[1]
    if fam == "ranga":                      # Ranga et al. Fig. 3: phases 2*pi*cos(xi)cos(xj)
        out = []
        for i, j in _pairs(n, "full"):
            f = np.pi * np.cos(X[:, i]) * np.cos(X[:, j]); out += [((i,), f), ((j,), f), ((i, j), f)]
        return out
    out = [((i,), X[:, i]) for i in range(n)]
    if fam in ("zz", "zzz"):
        out += [(s, (np.pi - X[:, s[0]]) * (np.pi - X[:, s[1]])) for s in _pairs(n, ent)]
    if fam == "zzz":
        out += [(s, np.prod(np.pi - X[:, list(s)], axis=1)) for s in _triples(n, ent)]
    return out

def _wht(S, n):
    N = S.shape[0]; S = S.reshape((N,) + (2,) * n)
    for ax in range(1, n + 1):
        a, b = np.take(S, 0, ax), np.take(S, 1, ax)
        S = np.stack([a + b, a - b], ax) / np.sqrt(2)
    return S.reshape(N, -1)

def states(X, fam, ent="full", reps=1):
    n = X.shape[1]; th = np.zeros((len(X), 2 ** n))
    for S, f in terms(X, fam, ent): th += 2 * f[:, None] * _parity(n, S)[None]
    D = np.exp(1j * th); psi = D / 2 ** (n / 2)
    for _ in range(reps - 1): psi = _wht(psi, n) * D
    return psi

def _zkernel(X, reps):
    """Product kernel of the Z map, computed qubit by qubit (any number of qubits)."""
    K = np.ones((len(X), len(X)))
    for i in range(X.shape[1]):
        p = np.exp(2j * X[:, i]); a = np.full(len(X), 1 / np.sqrt(2), complex); b = p / np.sqrt(2)
        for _ in range(reps - 1): a, b = (a + b) / np.sqrt(2), p * (a - b) / np.sqrt(2)
        K *= np.abs(np.outer(a.conj(), a) + np.outer(b.conj(), b)) ** 2
    return K

def qkernel(X, fam, ent="full", reps=1):
    if fam == "z": return _zkernel(X, reps)
    S = states(X, fam, ent, reps); K = np.abs(S.conj() @ S.T) ** 2
    return np.minimum(K, 1.0)

def sqd(X):
    s = (X ** 2).sum(1); return np.maximum(s[:, None] + s[None] - 2 * X @ X.T, 0)
def gamma_scale(Xtr):
    v = Xtr.var(); return 1.0 / (Xtr.shape[1] * v) if v > 0 else 1.0

def match_c(Xtr, fam, ent, reps, rng=0, m=200, target=0.5):
    """Label-free bandwidth: smallest c at which the median overlap of training pairs falls to `target`."""
    if len(Xtr) > m: Xtr = Xtr[np.random.RandomState(rng).choice(len(Xtr), m, replace=False)]
    iu = np.triu_indices(len(Xtr), 1)
    lo, hi = None, None
    for c in 2.0 ** np.arange(-10, 2.01, 0.5):
        if np.median(qkernel(c * Xtr, fam, ent, reps)[iu]) <= target: hi = c; break
        lo = c
    if hi is None: return float(lo)
    if lo is None: return float(hi)
    for _ in range(8):
        mid = np.sqrt(lo * hi)
        if np.median(qkernel(mid * Xtr, fam, ent, reps)[iu]) <= target: hi = mid
        else: lo = mid
    return float(np.sqrt(lo * hi))
