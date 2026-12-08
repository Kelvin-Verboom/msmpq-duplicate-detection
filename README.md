# MSMPQ: A scalable product duplicate detection solution using LSH

Individual assignment for the course *Text Mining and Recommender Systems (FEM21037)*,
accompanying the paper *Cutting Q(ueue)s: Accelerating Product Duplicate Detection
using Q-gram Preselection*.

## Objective

Detect duplicate TV listings across four webshops while comparing as few product
pairs as possible. Locality-Sensitive Hashing (LSH) preselects candidate pairs;
the Multi-component Similarity Method (MSM) then clusters only those candidates.
The project compares the preselection quality (pair completeness, pair quality,
F1\*) and the final duplicate detection quality (F1) against the fraction of
comparisons, for standard MSM, MSMP+ and the proposed extension MSMPQ.

## Methods

### Compared methods

- **Standard MSM** (van Bezu et al., 2015). Compares every eligible pair (different
  webshops, no brand conflict) using three components: key-value pairs with
  matching keys (q-gram similarity), model words in the remaining values, and a
  title component (cosine similarity with a TMWM/Levenshtein fallback). Pairs are
  clustered with adapted single-linkage hierarchical clustering. No LSH.
- **MSMP+** (Hartveld et al., 2018). Builds a binary vector per listing from model
  words in the title and in the feature values, computes MinHash signatures, and
  uses LSH with *b* bands of *r* rows to find candidate pairs. MSM only compares
  eligible candidate pairs. The only change to the original candidate selection is
  that surrounding brackets are stripped from title tokens before the model-word
  check (`(120hz` becomes `120hz`, while `(2010` is discarded because `2010` is
  purely numeric).
- **MSMPQ** (proposed extension). Identical to MSMP+, except that each model word
  is split into its character q-grams before MinHash (for example `1080p` with q = 3
  becomes `108`, `080`, `80p`). Model words of length at most q are kept as whole
  tokens. Partially matching model words (such as `1080p` and `1080`, or model
  numbers with a different suffix) therefore still share tokens. q is evaluated
  for 3, 4 and 5. q only changes the LSH input; the q-gram similarity inside MSM is
  unchanged (q = 3). In the code and in `results.csv` the variants are called
  `MSMP-q3`, `MSMP-q4` and `MSMP-q5`.

MinHash uses hash functions of the form h(x) = (a + b·x) mod p, where p is the
smallest prime larger than the number of rows of the binary matrix. In LSH, the r
signature values of a listing in a band serve directly as its bucket key, and two
listings form a candidate pair if they share a bucket in at least one band. Both
MinHash and LSH are implemented from scratch in `dupe_detection/lsh.py`.

### Candidate-only workflow

The five method configurations run independently. They share the bootstrap
samples and helper functions, but never pair tables or pairwise similarities.

- **Standard MSM**, per bootstrap: pair table of all eligible training pairs →
  grid search → pair table of all eligible test pairs for the selected gamma and
  alpha → clustering → test scores.
- **MSMP+ and MSMP-q**, per bootstrap: model-word (or q-gram) representations and
  MinHash signatures of the training and test sample, computed separately and
  reused for every (b, r). Then, per (b, r): LSH on the training signatures →
  unique candidate pairs → webshop and brand restrictions on these candidates only
  → candidate-only training pair table (reused within the grid search) → grid
  search → LSH on the test signatures → LSH metrics → candidate-only test pair
  table (selected gamma and alpha) → clustering → test scores.

Similarities are never computed for non-candidate pairs, there is no all-pairs
table before LSH, no union of candidate sets across configurations, and every
configuration builds its own table. `allowed_pairs()` inspects only the supplied
candidate pairs (normalised to unique pairs i < j, sorted), never all pairs. The
string-similarity caches in `msm.py` are cleared at the start of every pair table,
so no table reuses computations of another method or configuration. In the
clustering, non-candidate and otherwise prohibited pairs keep an infinite
distance; the adapted single-linkage algorithm is unchanged.

### Evaluation metrics

All metrics are computed on the out-of-bag test sample, per bootstrap, and then
averaged arithmetically over the bootstraps (F1 and F1\* are averaged directly, not
recomputed from averaged components). Actual duplicates are unordered pairs with
the same model_ID.

LSH preselection (candidate pairs **before** the webshop and brand restrictions):

- Fraction of comparisons = unique candidate pairs / all unordered pairs.
- Pair completeness (PC) = duplicate pairs among candidates / all duplicate pairs.
- Pair quality (PQ) = duplicate pairs among candidates / unique candidate pairs.
- F1\* = 2 · PQ · PC / (PQ + PC).

Final duplicate detection (pairs within predicted clusters):

- Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = harmonic mean.

A zero denominator gives 0. For standard MSM, the all-pairs convention is used:
fraction of comparisons = 1, PC = 1 and PQ = duplicate proportion of the test sample.
Computational efficiency is assessed through the fraction of comparisons, not runtime.

### Limitations

- The clustering uses a dense n × n distance matrix (quadratic memory), even when
  only few candidate pairs exist. This is acceptable for this data set but does not
  scale to very large data sets.
- Every LSH configuration needs its own grid search of 1,331 clustering runs, so the
  number of configurations is a trade-off between figure resolution and runtime.
- The restricted bootstrap intentionally departs from a plain bootstrap, so the
  samples are not fully independent draws.
- The best q is selected descriptively on test results (see *Best q* below).
- Bootstrap results with very few candidate pairs (the strictest settings) have a
  high variance.

## Data set

`data/TVs-all-merged.json`: 1,624 TV listings from Amazon, Newegg, Best Buy and
TheNerds, representing 1,262 unique TV models and grouped by `modelID`. There are
399 duplicate pairs, i.e. a duplicate proportion of 399 / 1,317,876 ≈ 0.000303 among
all unordered pairs. Each listing contains a shop identifier, a URL, a model ID, a
title and a set of key-value pairs.

The data set is the "Entity Resolution Data Set" made available by Flavius Frasincar
(Erasmus University Rotterdam) on his [personal website](https://personal.eur.nl/frasincar/),
and can be downloaded directly [here](https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip).

`model_ID` is used **only** to accept bootstrap samples, to score parameter
settings on the training sample, and to evaluate the out-of-bag test sample. It is
never used for the product representations, the candidate selection, the pairwise
similarities or the duplicate predictions.

`data/prepare_data.py` applies the same cleaning to all methods. It extends the
inch/hertz normalisation of Hartveld et al. (2018) with character normalisation,
reconstruction of mixed numbers, screen-size rounding, removal of hyphens inside
alphanumeric tokens and feature-key normalisation. Brands are extracted from the
uncleaned listings (brand feature first, otherwise an exact or fuzzy match in the
title) against Wikipedia's list of television manufacturers, extended with 14 brands
that only occur in titles. The full procedure is described in Appendix D of the paper.

## Repository structure

```text
project_root/
    README.md
    requirements.txt
    data/
        TVs-all-merged.json   the data set
        prepare_data.py       loading, data cleaning and brand extraction
        listing.py            Listing dataclass
    experiments/
        experiments.py        experimental settings, restricted bootstraps, the five method configurations
        evaluation.py         pairwise metrics: PC, PQ, F1*, precision, recall, F1, duplicate proportion
        results_export.py     CSV schema and incremental export to results.csv
        plots.py              run selection, best-q selection and the ten figures
        results.csv           created by experiments.py
        figures/              created by plots.py
    dupe_detection/
        msm.py                MSM: similarity components, pair tables, clustering, grid search
        msmp_plus.py          MSMP+ model words and MinHash signatures
        msmpq.py              MSMPQ: q-grams of the MSMP+ model words
        lsh.py                MinHash and LSH, implemented from scratch
        utils.py              text normalisation helper
```

## Reproducing results

All commands are run from the project root (the folder that contains this README).
The code requires Python 3.10 or newer.

**1. Install the dependencies**

```bash
pip install -r requirements.txt
```

**2. Run the experiment**

```bash
# Full experiment: ten bootstraps
python -m experiments.experiments --n_bootstraps 10

# Quick demonstration: one bootstrap
python -m experiments.experiments --n_bootstraps 1
```

Each run evaluates standard MSM, MSMP+ and MSMPQ (q = 3, 4 and 5) on the same
bootstrap samples. The bootstrap and LSH seeds are fixed, so a rerun gives the same
samples and candidate pairs. Every result row is appended to `experiments/results.csv`
as soon as it is computed, so earlier runs are kept rather than overwritten.
The one-bootstrap demonstration takes about 45 minutes; the full experiment takes
roughly ten times as long.

**3. Create the figures**

```bash
python -m experiments.plots
```

This uses the most recent complete run in `experiments/results.csv` and saves ten
figures to `experiments/figures/` (see *Output* below).

### Experimental settings

All settings are capitalised constants at the top of `experiments/experiments.py`.

| Setting | Value |
|---|---|
| Bootstraps | 10 (override with `--n_bootstraps`) |
| Bootstrap seed | 88 |
| Duplicate-proportion tolerance | 5% (relative) |
| MSM grid | alpha, gamma, epsilon, mu ∈ {0.0, 0.1, …, 1.0}; beta = 0 → 14,641 combinations |
| MinHash signature length | 1,200 |
| LSH seed | 88; bootstrap *i* uses seed 88 + *i* for its training and test signatures and for every method |
| LSH configurations | 14 common (b, r) settings, see below |
| q (MSMP-q) | 3, 4 and 5 |

Beta is fixed at zero throughout (approved by the professor; in the original MSM
paper it is tuned to zero in every bootstrap). For every bootstrap, every method
and every LSH configuration, the MSM parameters are tuned separately by maximising
the **training** F1 over the full grid. Only the selected combination is evaluated
on the out-of-bag test sample. Combinations that differ only in epsilon share one
clustering run (single linkage merges in the same order for every epsilon), so a
grid search needs 1,331 clustering runs instead of 14,641.

### Restricted bootstrap sampling

The experimental design uses restricted bootstrap sampling to keep the
duplicate-pair proportion approximately comparable across samples:

1. Draw N = 1,624 listing indices with replacement. Every drawn index is kept once
   in the training sample; all indices that were never drawn form the out-of-bag
   test sample. The samples are disjoint and together contain all listings.
2. Compute the duplicate proportion of both samples:
   `total_duplicate_pairs(S) / comb(len(S), 2)` (model_ID duplicates, all unordered
   pairs in the denominator, irrespective of webshop or brand).
3. Accept the draw only if **both** proportions lie within
   `[0.95, 1.05] × original_duplicate_proportion` (inclusive, relative tolerance of 5%).
   Otherwise the complete draw is rejected and redrawn.

One seeded random number generator is used for all draws and is never reset, so
the accepted bootstraps are reproducible, and a one-bootstrap run uses the same
first bootstrap as a ten-bootstrap run. All bootstraps are generated before any
method runs, and all methods use exactly the same accepted samples. About one in
six draws is accepted; the script stops with an error after 10,000 draws instead of
relaxing the criterion.

### LSH configurations

The (b, r) settings were fixed before the experiment with a preliminary analysis
on the **training listings of the first accepted bootstrap** only: for each of the
four LSH representations, the MinHash signatures were computed and the empirical
fraction of comparisons of each candidate setting was measured. No MSM
similarities, clustering, parameter tuning, labels or test data were used.

Fraction of comparisons on those 1,027 training listings (526,851 pairs):

| (b, r) | threshold ≈ (1/b)^(1/r) | MSMP+ | q = 3 | q = 4 | q = 5 | status |
|---|---|---|---|---|---|---|
| (600, 2) | 0.041 | 0.8449 | 0.9585 | 0.8624 | 0.7363 | used |
| (300, 2) | 0.058 | 0.7920 | 0.9055 | 0.8026 | 0.6653 | removed |
| (150, 2) | 0.082 | 0.7289 | 0.8297 | 0.6407 | 0.4988 | used |
| (75, 2) | 0.115 | 0.4712 | 0.7147 | 0.4774 | 0.3257 | used |
| (400, 3) | 0.136 | 0.4400 | 0.5414 | 0.3217 | 0.3535 | removed |
| (200, 3) | 0.171 | 0.3181 | 0.3144 | 0.2173 | 0.2770 | used |
| (100, 3) | 0.215 | 0.1754 | 0.2227 | 0.1254 | 0.1089 | used |
| (50, 3) | 0.271 | 0.1239 | 0.1388 | 0.0865 | 0.0556 | used |
| (150, 4) | 0.286 | 0.0773 | 0.0705 | 0.0392 | 0.0404 | used |
| (75, 4) | 0.340 | 0.0344 | 0.0402 | 0.0195 | 0.0201 | used |
| (120, 5) | 0.384 | 0.0198 | 0.0151 | 0.0097 | 0.0098 | used |
| (60, 5) | 0.441 | 0.0077 | 0.0094 | 0.0046 | 0.0036 | used |
| (100, 6) | 0.464 | 0.0052 | 0.0045 | 0.0030 | 0.0021 | removed |
| (150, 7) | 0.489 | 0.0035 | 0.0024 | 0.0016 | 0.0011 | added |
| (60, 7) | 0.557 | 0.0015 | 0.0014 | 0.0008 | 0.0006 | added |
| (75, 8) | 0.583 | 0.0009 | 0.0008 | 0.0005 | 0.0003 | removed |
| (100, 9) | 0.599 | 0.0006 | 0.0006 | 0.0004 | 0.0003 | added |
| (50, 10) | 0.676 | 0.0002 | 0.0003 | 0.0002 | 0.0002 | used |
| (25, 12) | 0.765 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | removed |

Reasoning:

- (300, 2) and (400, 3) were redundant: they fall between, or almost on top of,
  neighbouring settings in the high-fraction region, where pair completeness is
  already close to its maximum.
- (100, 6) almost coincided with (60, 5), and (75, 8) left a gap between 0.0009 and
  0.0052. They were replaced by (150, 7), (60, 7) and (100, 9), so that the low
  region, which matters most for PQ and F1\*, has roughly log-evenly spaced points
  (each about 2-3 times the previous one).
- (25, 12) produced about 53 training candidate pairs (fewer than the ~156
  training duplicate pairs) and only ~18 test candidates; it was nearly identical
  to (50, 10) and would give very noisy estimates.
- The signature length of 1,200 is needed for (600, 2), the setting closest to
  all pairs; computing the signatures takes well under a second.

The final 14 settings cover the fraction of comparisons from about 0.0002 to 0.85
(0.74 to 0.96 at the top, depending on the representation) and are used for all
bootstraps and all LSH-based methods.

### Results CSV

`experiments/results.csv` gets one row per method × bootstrap × LSH configuration
(standard MSM: one row per bootstrap), written as soon as each row is finished, so
an interrupted run keeps its completed rows. Every run gets a timestamp `run_id`
(YYYYMMDD-HHMMSS) and is appended, so several runs coexist in one file.

Columns: `run_id`, `design_version`, `method` (MSM, MSMP+, MSMP-q3, MSMP-q4,
MSMP-q5), `q`, `bootstrap` (starting at 0), run configuration (`n_bootstraps`,
`bootstrap_seed`, `lsh_seed`, `n_hashes`, `lsh_settings`, `q_values`,
`duplicate_tolerance`, `original_duplicate_proportion`), `b`, `r`, `threshold`,
`n_train`, `n_test`, `train_duplicate_proportion`, `test_duplicate_proportion`,
`n_candidates`, `n_compared`, `frac_comparisons`, `PC`, `PQ`, `F1_star`, `F1`,
`precision`, `recall`, and the selected `alpha`, `beta`, `gamma`, `epsilon`, `mu`.
`n_candidates` counts the unique LSH candidate pairs; `n_compared` counts the
eligible pairs for which MSM actually computed similarities. No runtimes are
stored. If an existing `results.csv` has different columns (an older design), the
experiment stops with an error rather than mixing designs; move that file away first.

### Run selection

`python -m experiments.plots` automatically uses the **most recent complete run**.
A run is complete if it has the requested number of distinct bootstraps, a
standard MSM row for every bootstrap, and exactly one row for every bootstrap and
LSH configuration for MSMP+ and for MSMP-q with q = 3, 4 and 5, with no missing or
duplicated rows and the current `design_version`. Incomplete runs are skipped with
a message; runs are never combined, and the latest run is not chosen per method.
The script prints the selected run ID and its number of bootstraps.

**Note:** a complete one-bootstrap demonstration is also a complete run. If it is
executed after a complete ten-bootstrap experiment, the plotting script uses the
newer one-bootstrap results. To plot the ten-bootstrap results again, remove the
demonstration rows from the CSV (or keep the demonstration in a separate copy).

### Best q

The main figures show the MSMP-q variant with the highest **average test F1**,
taken over all bootstraps and all LSH configurations of the selected run (equal
weight per bootstrap and configuration; ties go to the smaller q). This is a
descriptive comparison of the evaluated test results: q was not selected on
training data or validated on an additional test set. All q values remain in the
CSV and in the sensitivity analysis.

### Output

All figures are PNG files at 300 DPI in `experiments/figures/`:

- Main figures (MSMP+ and the best MSMP-q variant):
  `pair_completeness.png`, `pair_quality.png`, `f1_star.png`, `f1_score.png`.
- Sensitivity analysis (MSMP-q with q = 3, 4, 5; appendix):
  `q_sensitivity_pair_completeness.png`, `q_sensitivity_pair_quality.png`,
  `q_sensitivity_f1_star.png`, `q_sensitivity_f1_score.png`.
- 2x2 overviews of the four metrics (PQ and PC on top, F1\* and F1 below):
  `results_standard.png` (main methods) and `results_sensitivity.png` (q = 3, 4, 5).

Each point is one (b, r) configuration, averaged over the bootstraps on both axes;
the points are connected in order of their fraction of comparisons, without
interpolated points. Standard MSM is a horizontal benchmark line in the F1 figures.
PQ and F1\* use a logarithmic horizontal axis to make the low-comparison region
visible (`LOG_X_METRICS` in `plots.py`). Each method keeps the same colour and line
style in every figure. The script also prints the averages behind the figures, one
line per method and (b, r) configuration.

## References

- van Bezu, R., Borst, S., Rijkse, R., Verhagen, J., Vandic, D., & Frasincar, F.
  (2015). Multi-component similarity method for web product duplicate detection.
  In *Proceedings of the 30th Annual ACM Symposium on Applied Computing (SAC 2015)*,
  pp. 761–768. ACM. https://doi.org/10.1145/2695664.2695818
- van Dam, I., van Ginkel, G., Kuipers, W., Nijenhuis, N., Vandic, D., & Frasincar,
  F. (2016). Duplicate detection in web shops using LSH to reduce the number of
  computations. In *Proceedings of the 31st Annual ACM Symposium on Applied
  Computing (SAC 2016)*, pp. 772–779. ACM. https://doi.org/10.1145/2851613.2851861
- Hartveld, A., van Keulen, M., Mathol, D., van Noort, T., Plaatsman, T., Frasincar,
  F., & Schouten, K. (2018). An LSH-based model-words-driven product duplicate
  detection method. In *Advanced Information Systems Engineering (CAiSE 2018)*,
  LNCS 10816, pp. 409–423. Springer. https://doi.org/10.1007/978-3-319-91563-0_25
- Indyk, P., & Motwani, R. (1998). Approximate nearest neighbors: Towards removing
  the curse of dimensionality. In *Proceedings of the 30th Annual ACM Symposium on
  Theory of Computing (STOC 1998)*, pp. 604–613. ACM. https://doi.org/10.1145/276698.276876
- Leskovec, J., Rajaraman, A., & Ullman, J. D. (2014). *Mining of Massive Datasets*
  (2nd ed.), Chapter 3 (MinHash and LSH). Cambridge University Press.

## AI Statement

Claude (Opus 5.5, Anthropic) was used as an assistant during this project. It
helped with writing and refactoring code and with setting up this repository,
including its structure and documentation such as this README. All ideas are my
own, including the proposed MSMPQ extension, the experimental design and the
methodological choices. I reviewed and verified every change suggested by the
model before including it in the repository.
