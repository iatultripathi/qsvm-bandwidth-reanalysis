# Do published quantum SVM comparisons survive bandwidth tuning?

Code, protocol and results for the paper "Do published quantum SVM comparisons survive bandwidth tuning? A claim-level
re-evaluation" by Atul Tripathi, Akhtar Rasool and Nilay Khare (Maulana Azad National Institute of Technology, Bhopal).

We rebuilt 22 published accuracy comparisons between quantum support vector machines (QSVMs) and classical SVMs from four
papers, and changed only the kernel width and the evaluation.

It follows our benchmark of quantum feature maps on 58 datasets: Tripathi A, Rasool A, Khare N, Jhariya MK (2026)
A statistically rigorous benchmark of quantum feature maps across data types. Scientific Reports.
https://doi.org/10.1038/s41598-026-83414-5 (code: https://github.com/iatultripathi/QSVM-Benchmark-P3).

| 22 claims | Quantum better | Tie or equivalent | Classical better | Inconclusive |
| --- | --- | --- | --- | --- |
| As published | 3 | 6 | 13 | - |
| Re-tested at the published width | 0 | 5 | 6 | 11 |
| Re-tested with the width tuned | 0 | 17 | 3 | 2 |

"Equivalent" means within 5 accuracy points, shown by an equivalence test.

## Run it

Python 3.10 with the packages in `requirements.txt`. All commands are run from `code/`. Times are for four CPU cores and 3 GB
of memory.

| Step | Command | Time |
| --- | --- | --- |
| Datasets | `python get_data.py` | 1 min |
| Small training sets (Xu et al.) | `python run_small.py ../results/small_folds.csv 500` | 2 min |
| 22 claims, three width settings | `python run_claims.py ../results/claims_folds.csv all` | 25 min |
| Mechanism sweep | `python run_mechanism.py ../results/mechanism_folds.csv` | 7 min |
| Finite shots | `python run_shots.py ../results/shots_folds.csv` | 3 min |
| Cause breakdown | `python run_causes.py ../results/causes_folds.csv` | 14 min |
| Sensitivity checks | `python run_claims.py ../results/sens_folds.csv sens` | 6 min |
| Width sweep | `python run_sweep.py ../results/sweep_folds.csv` | 15 min |
| Closed-form width rule | `python run_rule.py ../results/rule_folds.csv ../results/similarity_folds.csv ../results/claims_folds.csv` | 4 min |
| Comparison with the Gaussian of Eq. (3) | `python run_surrogate.py ../results/surrogate_folds.csv ../results/claims_folds.csv ../results/rule_folds.csv` | 10 s |
| Check on the test split of Yadav et al. | `python check_yadav.py ../results/yadav_split.csv` | 5 s |
| Tables | `python analyse.py`, then `python analyse_more.py`, then `python check_theory.py` | 15 s |
| Figures | `python figures.py` | 10 s |

The `run_*` scripts append to their output file, so delete an old file before a fresh run. Random seeds are fixed in the
scripts. The results are included, so the tables and figures can be rebuilt without the long runs.

We tested this repository from a clean copy on a second computer (Linux, x86). All tables were rebuilt from the stored
results. Re-running the first three folds of every claim gave identical accuracies in 336 of 345 cases. The others differed
by one or two test samples, because ties between equally good settings are broken by rounding.

## Files

- `PROTOCOL.md` the analysis plan with its dated amendments
- `code/qk.py` exact fidelity kernels, median rule, RBF helpers
- `code/claims.py` the published numbers and the settings of every claim
- `code/get_data.py` downloads and checks the datasets; `data/README.md` lists their sources
- `results/*_folds.csv` one row per test fold (or random draw); every table is computed from these
- `results/yadav_split.csv` our kernels on the test split of Yadav et al. (claims Y1 and Y2)
- `results/tables/` the tables quoted in the paper
- `figures/` Figs. 1 to 4

## Contributions and use of AI

Atul Tripathi conceptualized the study and selected the published papers. The analysis code in this repository was developed and executed with assistance from Claude (Anthropic) and verified by the authors.

## Licence and citation

Code and results are under the MIT licence (`LICENSE`). The datasets are not included and keep their own terms.
To cite this work, use `CITATION.cff`.
