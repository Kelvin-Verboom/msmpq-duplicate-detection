"""Run the duplicate detection experiment: standard MSM, MSMP+ and MSMP-q (q = 3, 4 and 5).

All five method configurations use the same accepted bootstrap samples, but run
independently: every method builds its own pair tables, and the LSH-based methods
build a separate candidate-only pair table for every (b, r).

Per bootstrap:
- Standard MSM: pair table of all eligible training pairs -> grid search on training F1
  -> pair table of all eligible test pairs (selected gamma only) -> clustering -> test scores.
- MSMP+ and MSMP-q: MinHash signatures of the training and test sample (once per method),
  then per (b, r): LSH on the training signatures -> candidate-only pair table -> grid
  search on training F1 -> LSH on the test signatures -> LSH metrics -> candidate-only
  pair table (selected gamma only) -> clustering -> test scores.

Usage, from the project root:
    python -m experiments.experiments                  # ten bootstraps
    python -m experiments.experiments --n_bootstraps 1 # one-bootstrap demonstration
"""
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from data.listing import Listing
from data.prepare_data import DATA_PATH, prepare_full_data
from dupe_detection.lsh import approximate_threshold, lsh_candidates
from dupe_detection.msm import MSMParameters, build_pair_table, score_msm, select_msm_parameters
from dupe_detection.msmp_plus import TokenFunction, msmp_plus_model_words, msmp_plus_signature
from dupe_detection.msmpq import msmpq_token_fn
from experiments.evaluation import (
    F1_star,
    duplicate_proportion,
    evaluate_candidates,
    pair_quality,
    total_duplicate_pairs,
)
from experiments.results_export import RESULTS_PATH, append_results

# ---------------------------------------------------------------------------
# Experimental settings
# ---------------------------------------------------------------------------
N_BOOTSTRAPS = 5                # default number of bootstraps; override with --n_bootstraps
BOOTSTRAP_SEED = 88              # seed of the one generator used for all bootstrap draws

# Restricted bootstrap: the duplicate proportion of both the training and the test
# sample must lie within 5% (relative) of the duplicate proportion of the full data set.
DUPLICATE_TOLERANCE = 0.05
MAX_BOOTSTRAP_ATTEMPTS = 10_000  # stop with an error if this many draws are not enough

# MSM parameter grid: alpha, gamma, epsilon and mu from 0.0 to 1.0 in steps of 0.1,
# beta fixed at 0 (approved), so 11^4 = 14,641 parameter combinations per grid search.
PARAMETER_VALUES = [step / 10 for step in range(11)]
BETA = 0.0
EXPECTED_GRID_SIZE = len(PARAMETER_VALUES) ** 4

# LSH settings, shared by MSMP+ and every MSMP-q variant.
N_HASHES = 1200  # MinHash signature length
LSH_SEED = 88    # bootstrap i uses LSH_SEED + i, for its training and test sample and every method

# (b, r) from many to few candidates. Chosen with a preliminary analysis of the
# fraction of comparisons on the training listings of the first accepted bootstrap
# (MinHash and LSH only: no MSM, no labels, no test data); see the README.
# Approximate training fractions of comparisons for MSMP+ / MSMP-q3 / q4 / q5:
LSH_SETTINGS = [
    (600, 2),   # 0.845 / 0.959 / 0.862 / 0.736
    (150, 2),   # 0.729 / 0.830 / 0.641 / 0.499
    (75, 2),    # 0.471 / 0.715 / 0.477 / 0.326
    (200, 3),   # 0.318 / 0.314 / 0.217 / 0.277
    (100, 3),   # 0.175 / 0.223 / 0.125 / 0.109
    (50, 3),    # 0.124 / 0.139 / 0.087 / 0.056
    (150, 4),   # 0.077 / 0.071 / 0.039 / 0.040
    (75, 4),    # 0.034 / 0.040 / 0.020 / 0.020
    (120, 5),   # 0.020 / 0.015 / 0.010 / 0.010
    (60, 5),    # 0.0077 / 0.0094 / 0.0046 / 0.0036
    (150, 7),   # 0.0035 / 0.0024 / 0.0016 / 0.0011
    (60, 7),    # 0.0015 / 0.0014 / 0.0008 / 0.0006
    (100, 9),   # 0.0006 / 0.0006 / 0.0004 / 0.0003
    (50, 10),   # 0.0002 / 0.0003 / 0.0002 / 0.0002
]

# MSMP-q: sizes of the character q-grams of the model words (LSH input only).
Q_VALUES = [3, 4, 5]

# Method names, as written in the CSV.
MSM_METHOD = "MSM"
MSMP_PLUS_METHOD = "MSMP+"

# Changes whenever the experimental design changes, so the plots never mix designs.
DESIGN_VERSION = "restricted-bootstrap-candidate-only-v1"

def msmpq_method(q: int) -> str:
    """Return the CSV method name of MSMP-q for one q, e.g. 'MSMPQ-3'."""
    return f"MSMPQ-{q}"

# ---------------------------------------------------------------------------
# Small dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Bootstrap:
    """One accepted train/test split, shared by all methods."""
    index: int                          # bootstrap number, starting at 0, used as identifier in the CSV
    train_indices: list[int]            # positions of the in-bag listings in the full data set
    test_indices: list[int]             # positions of the out-of-bag listings in the full data set
    train: list[Listing]                # distinct in-bag listings
    test: list[Listing]                 # out-of-bag listings
    train_duplicate_proportion: float
    test_duplicate_proportion: float

@dataclass(frozen=True)
class RunInfo:
    """Information about the run that is written to every CSV row."""
    run_id: str
    n_bootstraps: int
    original_duplicate_proportion: float

# ---------------------------------------------------------------------------
# Terminal output
# ---------------------------------------------------------------------------
def log(message: str = "", indent: int = 0) -> None:
    """Print a message immediately, indented by two spaces per level."""
    print("  " * indent + message, flush=True)

def print_header(title: str) -> None:
    """Print a clearly visible section header."""
    log()
    log("=" * 78)
    log(title)
    log("=" * 78)

def format_duration(seconds: float) -> str:
    """Return a duration as h:mm:ss."""
    return str(timedelta(seconds=round(seconds)))

def report_progress(progress: dict) -> None:
    """Count one finished method configuration and print the elapsed and rough remaining time.

    The remaining time assumes every method configuration takes equally long, so it is
    only a rough indication. It is printed, never stored in the results.
    """
    progress["done"] += 1
    elapsed = perf_counter() - progress["started"]
    remaining = elapsed * (progress["total"] - progress["done"]) / progress["done"]
    log(f"[Progress] {progress['done']}/{progress['total']} method configurations done | "
        f"elapsed {format_duration(elapsed)} | rough remaining ~{format_duration(remaining)}")

def format_parameters(params: MSMParameters) -> str:
    """Return the MSM parameters as one short line."""
    return (f"alpha = {params.alpha:.1f}, beta = {params.beta:.1f}, gamma = {params.gamma:.1f}, "
            f"epsilon = {params.epsilon:.1f}, mu = {params.mu:.1f}")

# ---------------------------------------------------------------------------
# Checks of the settings
# ---------------------------------------------------------------------------
def check_settings() -> None:
    """Raise an error before any work is done if the settings are inconsistent."""
    for b, r in LSH_SETTINGS:
        if b < 1 or r < 1:
            raise ValueError(f"(b, r) = ({b}, {r}) must be positive.")
        if b * r > N_HASHES:
            raise ValueError(f"(b, r) = ({b}, {r}) needs {b * r} signature rows, but N_HASHES = {N_HASHES}.")

    if len(set(LSH_SETTINGS)) != len(LSH_SETTINGS):
        raise ValueError("LSH_SETTINGS contains the same (b, r) more than once.")

    if len(set(Q_VALUES)) != len(Q_VALUES) or min(Q_VALUES) < 1:
        raise ValueError("Q_VALUES must contain distinct positive integers.")

# ---------------------------------------------------------------------------
# Restricted bootstrap sampling
# ---------------------------------------------------------------------------
def split_listings(listings: list[Listing], in_bag: set[int]) -> tuple[list[int], list[int]]:
    """Return the positions of the in-bag (train) and out-of-bag (test) listings, in data order."""
    train_indices = [index for index in range(len(listings)) if index in in_bag]
    test_indices = [index for index in range(len(listings)) if index not in in_bag]
    return train_indices, test_indices

def check_bootstrap(split: Bootstrap, n_listings: int) -> None:
    """Raise an error if the training and test sample are not disjoint or do not cover all listings."""
    train, test = set(split.train_indices), set(split.test_indices)
    if train & test:
        raise RuntimeError(f"Bootstrap {split.index}: training and test sample overlap.")
    if train | test != set(range(n_listings)):
        raise RuntimeError(f"Bootstrap {split.index}: training and test sample do not cover all listings.")

def create_bootstraps(
    listings: list[Listing],
    n_bootstraps: int,
    seed: int = BOOTSTRAP_SEED,
    tolerance: float = DUPLICATE_TOLERANCE,
    max_attempts: int = MAX_BOOTSTRAP_ATTEMPTS,
) -> tuple[list[Bootstrap], float]:
    """Draw bootstraps until n_bootstraps of them satisfy the duplicate-proportion criterion.

    One bootstrap draw: N listing indices with replacement (N = number of listings);
    every sampled index is kept once for training, all indices never drawn form the
    out-of-bag test sample. The draw is accepted only if the duplicate proportions of
    both samples lie within [(1 - tolerance), (1 + tolerance)] times the proportion of
    the full data set (inclusive). A rejected draw is redrawn completely, with the same
    generator: the seed is set once, so the accepted bootstraps are reproducible.

    Returns the accepted bootstraps and the duplicate proportion of the full data set.
    """
    n_listings = len(listings)
    if n_bootstraps < 1:
        raise ValueError(f"The number of bootstraps must be at least 1, got {n_bootstraps}.")
    if n_listings < 4:
        raise ValueError(f"At least 4 listings are needed for a bootstrap, got {n_listings}.")

    # STEP 1: Duplicate proportion of the full data set and the acceptance bounds.
    original = duplicate_proportion(listings)
    if original == 0:
        raise ValueError("The data set has no duplicate pairs, so the acceptance criterion is undefined.")
    lower_bound = (1 - tolerance) * original
    upper_bound = (1 + tolerance) * original

    log(f"Original duplicate proportion: {original:.8f} "
        f"({total_duplicate_pairs(listings):,} duplicate pairs / {comb(n_listings, 2):,} pairs)")
    log(f"Acceptance bounds ({tolerance:.0%} relative tolerance): [{lower_bound:.8f}, {upper_bound:.8f}]")

    # STEP 2: Draw until enough bootstraps are accepted. One generator for all draws.
    rng = np.random.default_rng(seed)
    bootstraps = []
    n_attempts = 0
    n_rejected_total = 0
    n_rejected_since_last = 0

    while len(bootstraps) < n_bootstraps:
        if n_attempts >= max_attempts:
            raise RuntimeError(
                f"Only {len(bootstraps)} of {n_bootstraps} bootstraps satisfied the duplicate-proportion "
                f"criterion after {max_attempts:,} draws. The criterion is not relaxed automatically; "
                f"increase MAX_BOOTSTRAP_ATTEMPTS or DUPLICATE_TOLERANCE deliberately."
            )
        n_attempts += 1

        # Sample with replacement and retain each sampled index once.
        in_bag = set(rng.integers(0, n_listings, size=n_listings).tolist())
        train_indices, test_indices = split_listings(listings, in_bag)

        # Safeguard: both samples need at least two listings to have any pair.
        if len(train_indices) < 2 or len(test_indices) < 2:
            n_rejected_total += 1
            n_rejected_since_last += 1
            continue

        train = [listings[index] for index in train_indices]
        test = [listings[index] for index in test_indices]
        train_proportion = duplicate_proportion(train)
        test_proportion = duplicate_proportion(test)

        # Accept only if BOTH proportions lie within the inclusive bounds.
        accepted = (lower_bound <= train_proportion <= upper_bound
                    and lower_bound <= test_proportion <= upper_bound)
        if not accepted:
            n_rejected_total += 1
            n_rejected_since_last += 1
            continue

        split = Bootstrap(
            index=len(bootstraps),
            train_indices=train_indices,
            test_indices=test_indices,
            train=train,
            test=test,
            train_duplicate_proportion=train_proportion,
            test_duplicate_proportion=test_proportion,
        )
        check_bootstrap(split, n_listings)
        bootstraps.append(split)

        log(f"Bootstrap {split.index + 1}/{n_bootstraps} accepted after {n_rejected_since_last} rejected draw(s): "
            f"train {len(train):,} listings (proportion {train_proportion:.8f}), "
            f"test {len(test):,} listings (proportion {test_proportion:.8f})")
        n_rejected_since_last = 0

    log(f"Accepted {n_bootstraps} bootstrap(s) out of {n_attempts:,} draws "
        f"({n_rejected_total:,} rejected).")
    return bootstraps, original

# ---------------------------------------------------------------------------
# MSM parameter grid
# ---------------------------------------------------------------------------
def parameter_grid() -> list[MSMParameters]:
    """Return the MSM grid: alpha, gamma, epsilon and mu from 0.0 to 1.0 in steps of 0.1, beta = 0."""
    grid = [
        MSMParameters(alpha, BETA, gamma, epsilon, mu)
        for alpha, gamma, epsilon, mu in product(PARAMETER_VALUES, repeat=4)
    ]

    # Safeguards: the grid must be complete and beta must always be zero.
    if len(grid) != EXPECTED_GRID_SIZE:
        raise RuntimeError(f"The parameter grid has {len(grid):,} settings instead of {EXPECTED_GRID_SIZE:,}.")
    if any(params.beta != 0.0 for params in grid):
        raise RuntimeError("Beta must be zero in every parameter setting.")
    return grid

def grid_gammas_and_max_alpha(grid: list[MSMParameters]) -> tuple[list[float], float]:
    """Return the gammas and the largest alpha a training pair table must cover for the grid."""
    return sorted({params.gamma for params in grid}), max(params.alpha for params in grid)

# ---------------------------------------------------------------------------
# CSV rows
# ---------------------------------------------------------------------------
def base_row(run_info: RunInfo, method: str, q: int | None, split: Bootstrap) -> dict:
    """Return the columns that describe the run, the method and the bootstrap sample."""
    return {
        "run_id": run_info.run_id,
        "design_version": DESIGN_VERSION,
        "method": method,
        "q": q,
        "bootstrap": split.index,
        "n_bootstraps": run_info.n_bootstraps,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "lsh_seed": LSH_SEED,
        "n_hashes": N_HASHES,
        "lsh_settings": ";".join(f"{b}x{r}" for b, r in LSH_SETTINGS),
        "q_values": ";".join(str(value) for value in Q_VALUES),
        "duplicate_tolerance": DUPLICATE_TOLERANCE,
        "original_duplicate_proportion": run_info.original_duplicate_proportion,
        "n_train": len(split.train),
        "n_test": len(split.test),
        "train_duplicate_proportion": split.train_duplicate_proportion,
        "test_duplicate_proportion": split.test_duplicate_proportion,
    }

def print_test_scores(row: dict, indent: int) -> None:
    """Print the LSH and final duplicate detection metrics of one CSV row."""
    log(f"LSH preselection: PC = {row['PC']:.4f}, PQ = {row['PQ']:.4f}, F1* = {row['F1_star']:.4f}", indent)
    log(f"Duplicate detection: precision = {row['precision']:.4f}, recall = {row['recall']:.4f}, "
        f"F1 = {row['F1']:.4f}", indent)

# ---------------------------------------------------------------------------
# Standard MSM
# ---------------------------------------------------------------------------
def run_standard_msm(split: Bootstrap, grid: list[MSMParameters], run_info: RunInfo) -> dict:
    """Run standard MSM (all pairs, no LSH) on one bootstrap and return its CSV row."""
    gammas, max_alpha = grid_gammas_and_max_alpha(grid)

    # STEP 1: Pair table of all eligible training pairs, for every gamma in the grid.
    log(f"Training: computing MSM similarity components for all eligible pairs of "
        f"{len(split.train):,} listings ({comb(len(split.train), 2):,} pairs before restrictions).", 2)
    train_table = build_pair_table(split.train, gammas, max_alpha)

    # STEP 2: Grid search on the training sample.
    log(f"Training: grid search over {len(grid):,} parameter settings.", 2)
    params = select_msm_parameters(split.train, grid, table=train_table)
    log(f"Selected parameters (highest training F1): {format_parameters(params)}", 2)

    # STEP 3: Pair table of all eligible test pairs, for the selected gamma and alpha only.
    log(f"Out-of-bag evaluation: computing MSM similarity components for all eligible pairs of "
        f"{len(split.test):,} listings.", 2)
    test_table = build_pair_table(split.test, [params.gamma], params.alpha)

    # STEP 4: Clustering and test scores.
    scores = score_msm(split.test, params, table=test_table)

    # Standard MSM compares all pairs: every duplicate is a candidate, so PC is 1
    # and PQ is the share of duplicates among all possible pairs.
    n_pairs = comb(len(split.test), 2)
    pq = pair_quality(total_duplicate_pairs(split.test), n_pairs)
    pc = 1.0

    row = {
        **base_row(run_info, MSM_METHOD, None, split),
        "b": None,
        "r": None,
        "threshold": None,
        "n_candidates": n_pairs,
        "n_compared": test_table.n_pairs,
        "frac_comparisons": 1.0,
        "PC": pc,
        "PQ": pq,
        "F1_star": F1_star(pq, pc),
        **scores,          # F1, precision, recall
        **asdict(params),  # alpha, beta, gamma, epsilon, mu
    }
    print_test_scores(row, 2)
    return row

# ---------------------------------------------------------------------------
# MSMP+ and MSMP-q
# ---------------------------------------------------------------------------
def run_lsh_configuration(
    split: Bootstrap,
    grid: list[MSMParameters],
    train_signature: np.ndarray,
    test_signature: np.ndarray,
    b: int,
    r: int,
    method: str,
    q: int | None,
    run_info: RunInfo,
) -> dict:
    """Run one LSH-based method with one (b, r) on one bootstrap and return its CSV row.

    MSM similarities are computed only for eligible candidate pairs, in a pair table
    built for this (b, r) alone.
    """
    gammas, max_alpha = grid_gammas_and_max_alpha(grid)

    # STEP 1: LSH on the training signatures.
    train_candidates = lsh_candidates(train_signature, b, r)
    n_train_pairs = comb(len(split.train), 2)
    log(f"Training: {len(train_candidates):,} unique LSH candidate pairs "
        f"(fraction of comparisons {len(train_candidates) / n_train_pairs:.4f}).", 3)
    if not train_candidates:
        log("Training: no candidate pairs, so every parameter setting predicts no duplicates.", 3)

    # STEP 2: Candidate-only training pair table, reused for the whole grid search.
    log("Training: computing candidate-only MSM similarity components.", 3)
    train_table = build_pair_table(split.train, gammas, max_alpha, candidate_pairs=train_candidates)

    # STEP 3: Grid search on the training candidates.
    log(f"Training: grid search over {len(grid):,} parameter settings on {train_table.n_pairs:,} eligible pairs.", 3)
    params = select_msm_parameters(split.train, grid, table=train_table)
    log(f"Selected parameters (highest training F1): {format_parameters(params)}", 3)
    del train_table  # free the memory before the test table is built

    # STEP 4: LSH on the test signatures, and the LSH metrics of the test candidates
    # (before the webshop and brand restrictions).
    test_candidates = lsh_candidates(test_signature, b, r)
    lsh_metrics = evaluate_candidates(split.test, test_candidates)  # n_candidates, frac_comparisons, PQ, PC, F1_star
    log(f"Out-of-bag evaluation: {lsh_metrics['n_candidates']:,} unique LSH candidate pairs "
        f"(fraction of comparisons {lsh_metrics['frac_comparisons']:.4f}).", 3)

    # STEP 5: Candidate-only test pair table, for the selected gamma and alpha only.
    log("Out-of-bag evaluation: computing candidate-only MSM similarity components.", 3)
    test_table = build_pair_table(split.test, [params.gamma], params.alpha, candidate_pairs=test_candidates)

    # STEP 6: Clustering and test scores.
    scores = score_msm(split.test, params, table=test_table)

    row = {
        **base_row(run_info, method, q, split),
        "b": b,
        "r": r,
        "threshold": approximate_threshold(b, r),
        **lsh_metrics,
        "n_compared": test_table.n_pairs,
        **scores,          # F1, precision, recall
        **asdict(params),  # alpha, beta, gamma, epsilon, mu
    }
    print_test_scores(row, 3)
    return row

def run_lsh_method(
    split: Bootstrap,
    grid: list[MSMParameters],
    method: str,
    q: int | None,
    token_fn: TokenFunction,
    run_info: RunInfo,
    results_path: Path,
    progress: dict,
) -> list[dict]:
    """Run an LSH-based method on one bootstrap for every (b, r); store every row as soon as it is done.

    The method is defined by its token function: MSMP+ uses the MSMP+ model words,
    MSMP-q the q-grams of those model words.
    """
    # STEP 1: One signature per sample, reused by every (b, r). Each sample gets its
    # own tokens, so rule 2 of MSMP+ (title model words in the values) only uses
    # titles of that sample. Training and test use the same hash functions seed.
    representation = "model-word" if q is None else f"{q}-gram"
    seed = LSH_SEED + split.index
    log(f"Generating {representation} representations and MinHash signatures "
        f"(length {N_HASHES}, seed {seed}) for the training and test sample.", 2)
    train_signature = msmp_plus_signature(split.train, N_HASHES, seed, token_fn)
    test_signature = msmp_plus_signature(split.test, N_HASHES, seed, token_fn)

    # STEP 2: Every (b, r), each with its own candidates and pair tables.
    rows = []
    for setting_number, (b, r) in enumerate(LSH_SETTINGS, start=1):
        log(f"{method} | LSH configuration {setting_number}/{len(LSH_SETTINGS)}: "
            f"(b, r) = ({b}, {r}), threshold ~{approximate_threshold(b, r):.3f}", 2)
        row = run_lsh_configuration(split, grid, train_signature, test_signature, b, r, method, q, run_info)

        log(f"Exporting results to {results_path.name}.", 3)
        append_results([row], results_path)
        rows.append(row)
        report_progress(progress)

    return rows

# ---------------------------------------------------------------------------
# Complete experiment
# ---------------------------------------------------------------------------
def print_summary(rows: list[dict]) -> None:
    """Print the averages over the bootstraps, per method and (b, r)."""
    print_header("Summary: averages over the bootstraps")
    for method in dict.fromkeys(row["method"] for row in rows):
        method_rows = [row for row in rows if row["method"] == method]
        n_bootstraps = len({row["bootstrap"] for row in method_rows})
        log(f"{method} over {n_bootstraps} bootstrap(s), average F1 {mean(row['F1'] for row in method_rows):.4f}")

        for setting in dict.fromkeys((row["b"], row["r"]) for row in method_rows):
            setting_rows = [row for row in method_rows if (row["b"], row["r"]) == setting]
            label = f"(b, r) = ({setting[0]}, {setting[1]})" if setting[0] is not None else "all pairs"
            log(f"{label:20s} | frac {mean(row['frac_comparisons'] for row in setting_rows):.4f} | "
                f"PC {mean(row['PC'] for row in setting_rows):.4f} | "
                f"PQ {mean(row['PQ'] for row in setting_rows):.4f} | "
                f"F1* {mean(row['F1_star'] for row in setting_rows):.4f} | "
                f"F1 {mean(row['F1'] for row in setting_rows):.4f}", 1)

def run_experiment(
    n_bootstraps: int = N_BOOTSTRAPS,
    results_path: Path = RESULTS_PATH,
    data_path: Path = DATA_PATH,
) -> list[dict]:
    """Run all five method configurations on the same accepted bootstraps and store the results."""
    check_settings()
    grid = parameter_grid()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    print_header(f"Experiment {run_id}: {n_bootstraps} bootstrap(s)")
    log(f"Methods: {MSM_METHOD}, {MSMP_PLUS_METHOD}, " + ", ".join(msmpq_method(q) for q in Q_VALUES))
    log(f"Parameter grid: {len(grid):,} settings (beta = {BETA}); "
        f"{len(LSH_SETTINGS)} LSH configurations; signature length {N_HASHES}")
    log(f"Results file: {results_path}")

    # STEP 1: Data.
    print_header("Loading and cleaning the data set")
    listings = prepare_full_data(data_path)
    log(f"Loaded {len(listings):,} listings from {Path(data_path).name}.")

    # STEP 2: All accepted bootstraps, before any method runs.
    print_header("Generating and validating the bootstrap samples")
    bootstraps, original = create_bootstraps(listings, n_bootstraps)
    run_info = RunInfo(run_id, n_bootstraps, original)

    # STEP 3: Every method on every bootstrap, sequentially.
    lsh_methods = [(MSMP_PLUS_METHOD, None, msmp_plus_model_words)]
    lsh_methods += [(msmpq_method(q), q, msmpq_token_fn(q)) for q in Q_VALUES]

    progress = {
        "done": 0,
        "total": n_bootstraps * (1 + len(lsh_methods) * len(LSH_SETTINGS)),
        "started": perf_counter(),
    }

    rows = []
    for split in bootstraps:
        print_header(f"Bootstrap {split.index + 1}/{n_bootstraps}: "
                     f"{len(split.train):,} training and {len(split.test):,} test listings")

        # Standard MSM.
        log(f"Method 1/{1 + len(lsh_methods)}: {MSM_METHOD} (all pairs, no LSH)", 1)
        row = run_standard_msm(split, grid, run_info)
        log(f"Exporting results to {results_path.name}.", 2)
        append_results([row], results_path)
        rows.append(row)
        report_progress(progress)
        log(f"{MSM_METHOD} finished for bootstrap {split.index + 1}.", 1)

        # MSMP+ and MSMP-q.
        for method_number, (method, q, token_fn) in enumerate(lsh_methods, start=2):
            q_text = f" (q = {q})" if q is not None else ""
            log(f"Method {method_number}/{1 + len(lsh_methods)}: {method}{q_text}", 1)
            rows += run_lsh_method(split, grid, method, q, token_fn, run_info, results_path, progress)
            log(f"{method} finished for bootstrap {split.index + 1}.", 1)

        log(f"Bootstrap {split.index + 1}/{n_bootstraps} finished.")

    print_summary(rows)
    log()
    log(f"Run {run_id} complete: {len(rows)} rows stored in {results_path}.")
    return rows

def positive_integer(text: str) -> int:
    """Convert a command-line argument to a positive integer, or raise an argparse error."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return value

def main() -> None:
    parser = argparse.ArgumentParser(description="Run MSM, MSMP+ and MSMP-q on restricted bootstrap samples.")
    parser.add_argument("--n_bootstraps", type=positive_integer, default=N_BOOTSTRAPS,
                        help=f"number of accepted bootstraps (default: {N_BOOTSTRAPS})")
    args = parser.parse_args()

    run_experiment(args.n_bootstraps)

if __name__ == "__main__":
    main()
