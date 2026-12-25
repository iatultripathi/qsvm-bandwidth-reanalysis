"""Check of our rebuild on the test split of Yadav et al. (claims Y1 and Y2).

Settings follow Table 5 of their paper and their script updatedhybrid.py (https://doi.org/10.5281/zenodo.17721135):
seven features chosen by mutual information on all rows, 80/20 stratified split with random_state=42,
z-scores fitted on the training rows, one layer, full entanglement, SVC with C=1.
Usage: python check_yadav.py ../results/yadav_split.csv
"""
import sys, numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
import qk

# published external test results (their Table 8): correct predictions and confusion matrix
PUB = {"z": (108, [[38, 4], [2, 70]]), "zz": (98, [[31, 11], [5, 67]])}

if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    top = np.argsort(mutual_info_classif(X, y, random_state=42))[-7:]
    a, b, ya, yb = train_test_split(X[:, top], y, test_size=0.2, stratify=y, random_state=42)
    s = StandardScaler().fit(a); Z = np.vstack([s.transform(a), s.transform(b)]); n = len(a)

    def score(K):
        p = SVC(kernel="precomputed", C=1).fit(K[:n, :n], ya).predict(K[n:, :n])
        return int((p == yb).sum()), confusion_matrix(yb, p).tolist()

    rows = []
    for fam in ("z", "zz"):
        c = qk.match_c(Z[:n], fam, "full", 1)
        for width, v in (("published (c = 1)", 1.0), ("median rule", c)):
            k, cm = score(qk.qkernel(v * Z, fam, "full", 1))
            pub = PUB[fam] if v == 1.0 else (None, None)
            rows.append(dict(model="QSVM " + fam.upper(), width=width, c=round(v, 4), correct=k, of=len(yb),
                             accuracy=round(k / len(yb), 4), confusion=cm, published_correct=pub[0], published_confusion=pub[1]))
    k, cm = score(np.exp(-qk.gamma_scale(Z[:n]) * qk.sqd(Z)))
    rows.append(dict(model="SVM RBF", width="default", c=None, correct=k, of=len(yb), accuracy=round(k / len(yb), 4), confusion=cm))
    d = pd.DataFrame(rows).astype({"published_correct": "Int64"}); d.to_csv(sys.argv[1], index=False); print(d.to_string(index=False))
