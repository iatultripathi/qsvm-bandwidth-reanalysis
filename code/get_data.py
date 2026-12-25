"""Download the datasets that do not ship with scikit-learn into ../data and check them.

The files are not part of this repository. This script fetches each one from the public copy that we used, pinned to a
fixed version, and stops if the content differs. The original sources are listed in ../data/README.md.
Usage: python get_data.py        (needs the package `rdata` for the prostate file)
"""
import hashlib, os, tempfile, urllib.request
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RAW = "https://raw.githubusercontent.com/"
FILES = {  # file: (address of the copy, MD5)
    "pima.csv": ("jbrownlee/Datasets/d20fcb6402ae34e653d4513b00f39257bb37ed7f/pima-indians-diabetes.csv",
                 "56a8d8ae619fcc223941e54f361b8406"),
    "glass.csv": ("jbrownlee/Datasets/d20fcb6402ae34e653d4513b00f39257bb37ed7f/glass.csv",
                  "fe4b8ac471374e4b61eb24e8328fa443"),
    "cleveland_raw.csv": ("prajwalgotmare/Cleveland-Heart-Disease-Analysis-and-Prediction/"
                          "849de617083ba4cb1d8b16fb1b1ffc5c32b7b2b6/Heart_disease_cleveland_new.csv",
                          "8ee7d274d97a5cf1498defd47a6c7755"),
    "chsl.csv": ("dileep-lingamallu/Heart-Disease-Prediction-Dataset/20a61a26134c00e736b6285b43f07f8a7178e62f/heart.csv",
                 "6481ed154d5b8ff83d7c09007aaa6ed0"),
    "framingham.csv": ("sta210-sp20/datasets/d0b47816b709388c8602ee02729f7e93bd53ee20/framingham.csv",
                       "7022cf016eefb6d3747447589423dab0"),
    "obesity.csv": ("Arnyroid/obese-tree/b7583c2eaa72cf37261ca76742b6fd53ef6b2daf/ObesityDataSet_raw_and_data_sinthetic.csv",
                    "aff636fcccdf0a24ed7186e48bad2548"),
    "academic.csv": ("giadacasas/academic-success-analysis/823d0149ae514087870e14dd2224abe8490a4356/data/raw/data.csv",
                     "9b2b50f41d0cefbbc3e8222d60032d91"),
}
PROSTATE = "cran/spls/e3a2ab62ead4c84f78baf81bd3ecda4e70316961/data/prostate.RData"   # R package spls 2.2-3
PROSTATE_SHA = "81c1b01d6ca171ce39a6148a08842dd860a28976e557d83df8c9bebd1842a1eb"     # of the arrays, see below


def fetch(path):
    with urllib.request.urlopen(RAW + path, timeout=60) as r: return r.read()


def sha(X, y): return hashlib.sha256(X.astype("<f8").tobytes() + y.astype("<i8").tobytes()).hexdigest()


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    for name, (path, md5) in FILES.items():
        target = os.path.join(DATA, name)
        if os.path.exists(target) and hashlib.md5(open(target, "rb").read()).hexdigest() == md5: print("have ", name); continue
        blob = fetch(path)
        if hashlib.md5(blob).hexdigest() != md5: raise SystemExit(f"{name}: the downloaded file differs from the one we used")
        with open(target, "wb") as f: f.write(blob)
        print("saved", name)
    target = os.path.join(DATA, "prostate_singh.npz")
    if os.path.exists(target) and sha(*(np.load(target)[k] for k in ("X", "y"))) == PROSTATE_SHA: print("have  prostate_singh.npz")
    else:
        import rdata
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "prostate.RData")
            with open(p, "wb") as f: f.write(fetch(PROSTATE))
            z = rdata.read_rda(p)["prostate"]
        X, y = np.asarray(z["x"], dtype=np.float32), np.asarray(z["y"]).astype(np.int64)
        if sha(X, y) != PROSTATE_SHA: raise SystemExit("prostate_singh.npz: the downloaded data differ from the ones we used")
        np.savez_compressed(target, X=X, y=y); print("saved prostate_singh.npz")
