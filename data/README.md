# Datasets

The dataset files are not part of this repository, because most of the public copies we used do not state a licence.
Run `python get_data.py` in `code/` to fetch them. The script takes the same copies, pinned to a fixed version, and checks
that their content is unchanged.

Iris, Wine, Breast Cancer Wisconsin (Diagnostic) and the digits ship with scikit-learn and need no download.

| File | Dataset | Original source | Copy used |
| --- | --- | --- | --- |
| `pima.csv` | Pima Indians diabetes, 768 rows | Smith et al. (1988), [PMC2245318](https://pmc.ncbi.nlm.nih.gov/articles/PMC2245318) | GitHub `jbrownlee/Datasets` |
| `glass.csv` | Glass Identification, 214 rows | UCI, [10.24432/C5WW2P](https://doi.org/10.24432/C5WW2P) | GitHub `jbrownlee/Datasets` |
| `cleveland_raw.csv` | Heart Disease (Cleveland), 303 rows | UCI, [10.24432/C52P4X](https://doi.org/10.24432/C52P4X) | GitHub `prajwalgotmare/Cleveland-Heart-Disease-Analysis-and-Prediction` |
| `chsl.csv` | Heart disease (CHSL), 1,025 rows, 302 of them distinct | [Kaggle, johnsmith88/heart-disease-dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) | GitHub `dileep-lingamallu/Heart-Disease-Prediction-Dataset` |
| `framingham.csv` | Framingham teaching data, 4,240 rows | [Kaggle, dataset version 3493583](https://www.kaggle.com/dsv/3493583), as cited by Abdulsalam and Ahmad (4,238 rows there) | GitHub `sta210-sp20/datasets` |
| `obesity.csv` | Obesity levels, 2,111 rows | UCI, [10.24432/C5H31Z](https://doi.org/10.24432/C5H31Z) | GitHub `Arnyroid/obese-tree` |
| `academic.csv` | Students' dropout and academic success, 4,424 rows | UCI, [10.24432/C5MC89](https://doi.org/10.24432/C5MC89) | GitHub `giadacasas/academic-success-analysis` |
| `prostate_singh.npz` | Prostate microarray, 102 samples, 6,033 genes | Singh et al. (2002), [10.1016/S1535-6108(02)00030-2](https://doi.org/10.1016/S1535-6108%2802%2900030-2) | R package `spls` 2.2-3, object `prostate` |
