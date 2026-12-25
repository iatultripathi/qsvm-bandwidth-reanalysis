"""The claims under test: published numbers, data loaders and per-claim settings."""
import os, numpy as np, pandas as pd
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
def _csv(f, **k): return pd.read_csv(os.path.join(DATA, f), **k)

def load(name):
    if name == "iris": return load_iris(return_X_y=True)
    if name == "wine": return load_wine(return_X_y=True)
    if name == "wdbc": return load_breast_cancer(return_X_y=True)
    if name == "pima": d = _csv("pima.csv", header=None); return d.iloc[:, :-1].values.astype(float), d.iloc[:, -1].values
    if name == "prostate": z = np.load(os.path.join(DATA, "prostate_singh.npz")); return z["X"].astype(float), z["y"]
    if name in ("cleveland", "chsl", "chsl_unique"):
        d = _csv("cleveland_raw.csv" if name == "cleveland" else "chsl.csv")
        if name == "chsl_unique": d = d.drop_duplicates()
        return d.iloc[:, :-1].values.astype(float), d.iloc[:, -1].values
    if name == "glass": d = _csv("glass.csv", header=None); return d.iloc[:, :-1].values.astype(float), d.iloc[:, -1].values
    if name == "framingham":
        d = _csv("framingham.csv"); X = d[["male", "education", "currentSmoker", "BPMeds"]]
        return X.values.astype(float), d["TenYearCHD"].values          # NaN mean-imputed in fold
    if name == "obesity":
        d = _csv("obesity.csv"); d["Gender"] = (d["Gender"] == "Male").astype(float)
        return d[["Gender", "Age", "Height", "FCVC", "Weight"]].values.astype(float), pd.factorize(d["NObeyesdad"], sort=True)[0]
    if name == "academic":
        d = _csv("academic.csv", sep=";"); d.columns = [c.strip() for c in d.columns]
        cols = ["Daytime/evening attendance", "Debtor", "Tuition fees up to date", "Scholarship holder",
                "Curricular units 2nd sem (enrolled)", "Curricular units 2nd sem (approved)", "Curricular units 1st sem (approved)"]
        return d[cols].values.astype(float), pd.factorize(d["Target"], sort=True)[0]
    raise KeyError(name)

# prep: ('pca', k, lo, hi) = standardise, PCA to k, min-max to [lo, hi]; ('mi', k) = standardise, top-k mutual information;
#       ('minmax',) = mean-impute, min-max to [0, 1]
N2 = ("pca", 2, -1, 1)
def C(id, paper, data, enc, fam, ent, reps, prep, pc, pq): return dict(id=id, paper=paper, data=data, enc=enc, fam=fam, ent=ent, reps=reps, prep=prep, pub_c=pc, pub_q=pq)
MAIN = [
 C("N1","Naresh & Reddi","pima","ZZ","zz","full",[2],N2,.75,.74),
 C("N2","Naresh & Reddi","wine","ZZ","zz","full",[2],N2,.97,.97),
 C("N3","Naresh & Reddi","prostate","ZZ","zz","full",[2],N2,.92,1.00),
 C("N4","Naresh & Reddi","wdbc","ZZ","zz","full",[2],N2,.94,.92),
 C("N5","Naresh & Reddi","iris","ZZ","zz","full",[2],N2,1.00,.85),
 C("R1","Ranga et al.","iris","ZZ","zz","full",[1],("pca",4,-1,1),.97,.97),
 C("R2","Ranga et al.","iris","Pauli","ranga","full",[1],("pca",4,-1,1),.97,.90),
 C("R3","Ranga et al.","iris","Z","z","full",[1],("pca",4,-1,1),.97,.93),
 C("R4","Ranga et al.","wine","ZZ","zz","full",[1],("pca",12,-1,1),.97,.94),
 C("R5","Ranga et al.","wine","Pauli","ranga","full",[1],("pca",12,-1,1),.97,.53),
 C("R6","Ranga et al.","wine","Z","z","full",[1],("pca",12,-1,1),.97,.97),
 C("R7","Ranga et al.","iris","ZZ","zz","full",[1],N2,.90,.87),
 C("R8","Ranga et al.","iris","Pauli","ranga","full",[1],N2,.90,.78),
 C("R9","Ranga et al.","iris","Z","z","full",[1],N2,.90,.70),
 C("Y1","Yadav et al.","wdbc","Z","z","full",[1],("mi",7),.9737,.9474),
 C("Y2","Yadav et al.","wdbc","ZZ","zz","full",[1],("mi",7),.9737,.8596),
 C("A1","Abdulsalam & Ahmad","cleveland","Z","z","full",[1,2,3,5],("minmax",),.869,.885),
 C("A2","Abdulsalam & Ahmad","framingham","Z","z","full",[1,2,3,5],("minmax",),.856,.856),
 C("A3","Abdulsalam & Ahmad","chsl","Z","z","full",[1,2,3,5],("minmax",),1.0,1.0),
 C("A4","Abdulsalam & Ahmad","glass","Z","z","full",[1,2,3,5],("minmax",),.744,.721),
 C("A5","Abdulsalam & Ahmad","obesity","Z","z","full",[1,2,3,5],("minmax",),.950,.965),
 C("A6","Abdulsalam & Ahmad","academic","Z","z","full",[1,2,3,5],("minmax",),.746,.746),
]
EXTRA = [C("A3u","Abdulsalam & Ahmad (duplicates removed)","chsl_unique","Z","z","full",[1,2,3,5],("minmax",),1.0,1.0)]
# Sensitivity checks added after the main run had started (see PROTOCOL.md, amendments)
SENS = [
 C("R1s","Ranga et al. (Algorithm 1 circuit)","iris","ZZ","zz","linear",[2],("pca",4,-1,1),.97,.97),
 C("R4s","Ranga et al. (Algorithm 1 circuit)","wine","ZZ","zz","linear",[2],("pca",12,-1,1),.97,.94),
 C("R7s","Ranga et al. (Algorithm 1 circuit)","iris","ZZ","zz","linear",[2],N2,.90,.87),
 C("R2f","Ranga et al. (inputs in [0, 1])","iris","Pauli","ranga","full",[1],("pca",4,0,1),.97,.90),
 C("R5f","Ranga et al. (inputs in [0, 1])","wine","Pauli","ranga","full",[1],("pca",12,0,1),.97,.53),
 C("R8f","Ranga et al. (inputs in [0, 1])","iris","Pauli","ranga","full",[1],("pca",2,0,1),.90,.78),
 C("N3s","Naresh & Reddi (50 genes chosen in fold)","prostate","ZZ","zz","full",[2],("kbest",50,2,-1,1),.92,1.00),
]
