# Analysis protocol (written 24 Dec 2026, before any claim re-test was run)

Status: internal protocol, not a public preregistration. One pilot had already been seen: four benchmark
datasets x Z/ZZ/ZZZ-Pauli maps, inputs in [0, pi], where tuning the bandwidth closed the gap to RBF.
No result for any published claim's own setup had been seen when this was written.

## Claims
Main family: every QSVM-vs-SVM test accuracy pair, for a gate-based fidelity kernel with an adjustable input
scale, that the 20-paper set reports on a dataset we can obtain. 22 claims:
Naresh & Reddi 5; Ranga et al. 9 (Iris-4, Wine-12, Iris-2 x ZZ, Pauli, Z; held-out scores of Tables 5-6);
Yadav et al. 2 (Z, ZZ; the 'Pauli' rows are identical to ZZ digit for digit); Abdulsalam & Ahmad 6.
Secondary, reported apart: Xu et al. 3 averages (training sets of 8 or 16; setup only partly specified).
Published verdict: tie if |QSVM - SVM| < 0.01, else win/loss. For papers with several classical kernels the
published classical value is the best of them.

## Arms (each claim keeps its own features, classes, circuit and input range)
D  default width : quantum bandwidth c = 1; RBF gamma = 'scale'. C tuned for both.
H  median rule   : c set without labels so that the median overlap of training pairs is 1/2.
                   RBF as in D. C tuned for both.
T  tuned width   : c in 2^-7..2^2 and C tuned jointly; RBF gamma in 2^-6..2^3 x 'scale' and C tuned jointly
                   (10 widths x 5 C each).
C in {0.1, 1, 10, 100, 1000}. Where the paper tuned circuit repetitions we do too, in all arms.
Selection: stratified 3-fold CV on the outer training fold. Ties go to the width nearest 1, then C nearest 1.
All preprocessing is fitted on the outer training fold.

## Evaluation
Repeated stratified 5-fold CV: 10 repeats (n <= 1000) or 5 repeats (n > 1000). Datasets above 2,200 rows
are reduced once to 2,000 stratified rows. Metric: accuracy.
Inference: one Nadeau-Bengio corrected t-test per claim and arm on all fold differences (rho = 1/4);
Holm correction over the 22 claims within an arm.
Equivalence: two one-sided tests, margin +/- 0.05 accuracy, Holm-corrected in the same way.
Verdict: quantum better / classical better (difference test), else equivalent (TOST), else inconclusive.

## Other experiments
Cause breakdown: 4 benchmark datasets x 3 maps, 2x2x2x2 design (preprocessing on all data vs in-fold;
fixed vs searched circuit; quantum width 1 vs tuned; RBF width default vs tuned) and spread across repeats.
Mechanism: overlap and accuracy against bandwidth, 2-12 qubits, 1-3 repetitions.

## Amendments
24 Dec 2026, after a two-fold smoke test on five claims and before the full run: arm H first matched the
median overlap of the RBF kernel at gamma='scale'. With two qubits that target can lie below what the circuit
can reach, so the rule had no solution (seen on N5). It was replaced by a fixed target of 1/2, reachable by every circuit.
24 Dec 2026, after the first nine claims of the main run had been seen, two exploratory additions were made. They do not
change the main family or its tests.
(a) Sensitivity checks: Ranga et al.'s ZZ claims with the circuit of their Algorithm 1 (two linear repetitions) instead of
    their Figs 1-2 (one full repetition); Naresh & Reddi's prostate claim with 50 genes chosen by F-test inside each training
    fold, because PCA on all 6,033 genes did not reproduce even their classical accuracy.
(b) A bandwidth sweep for every claim, to see which verdicts each published comparison could have returned.
(c) After 18 claims: a diagnostic for the three claims that stayed worse after tuning (R2, R5, R8). Their circuit uses the
    phases cos(x_i)cos(x_j), which cannot tell x from -x, and the inputs lie in [-1, 1]. The same claims are re-run with
    inputs in [0, 1], where the cosine is one-to-one.
(d) After all 22 claims and the mechanism sweep: a closed-form 'variance rule' for the width of the Z and ZZ circuits, which sets the
    effective width to sqrt(2), the value that gamma = 'scale' gives an RBF kernel on standardised data; and the similarity
    (centred kernel alignment) of every quantum kernel to its nearest RBF kernel.
Note added after the runs: for R8 (cosine circuit, two inputs) the median overlap stays above 1/2 at every width, so the median rule
    returned its upper limit, c = 4.
25 Dec 2026, after all results were final: the script shared by Yadav et al. (https://doi.org/10.5281/zenodo.17721135) was read.
    It confirms the features, scaling, circuits and C used for Y1 and Y2, so nothing was re-run. It chooses the features on all rows,
    before the split; we choose them inside each training fold. `code/check_yadav.py` applies our kernels to their test split.
