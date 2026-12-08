"""Pairwise evaluation of LSH candidates and MSM clusters against model_ID labels.

model_ID is only used here: to accept bootstrap samples, to score parameter
settings on the training sample, and to evaluate the out-of-bag test sample.
"""
from itertools import combinations
from math import comb
from data.listing import Listing

def total_duplicate_pairs(listings: list[Listing]) -> int:
    """Return the number of actual duplicate pairs in a list of listings, based on model_ID."""
    # Group listings by model_ID.
    listings_by_model: dict[str, list[Listing]] = {}
    for listing in listings:
        listings_by_model.setdefault(listing.model_ID, []).append(listing)

    # Every pair within a group is a duplicate pair.
    return sum(comb(len(group), 2) for group in listings_by_model.values())

def duplicate_proportion(listings: list[Listing]) -> float:
    """Return the share of all unordered listing pairs that are actual duplicates (model_ID).

    Every pair counts in the denominator, irrespective of webshop or brand.
    Used to accept or reject bootstrap samples, never to detect duplicates.
    """
    total_pairs = comb(len(listings), 2)
    return total_duplicate_pairs(listings) / total_pairs if total_pairs else 0.0

def count_duplicates_in_pairs(listings: list[Listing], pairs: set[tuple[int, int]]) -> int:
    """Return how many candidate pairs (index tuples into listings) are actual duplicates."""
    return sum(1 for i, j in pairs if listings[i].model_ID == listings[j].model_ID)

def pair_quality(duplicates_found: int, n_candidates: int) -> float:
    """Return the fraction of candidate pairs that are actual duplicates."""
    return duplicates_found / n_candidates if n_candidates else 0.0

def pair_completeness(duplicates_found: int, total_duplicates: int) -> float:
    """Return the fraction of actual duplicate pairs that are among the candidates."""
    return duplicates_found / total_duplicates if total_duplicates else 0.0

def precision(tp: int, fp: int) -> float:
    """Return the fraction of predicted duplicate pairs that are correct."""
    predicted_positives = tp + fp
    return tp / predicted_positives if predicted_positives else 0.0

def recall(tp: int, fn: int) -> float:
    """Return the fraction of actual duplicate pairs that were detected."""
    actual_positives = tp + fn
    return tp / actual_positives if actual_positives else 0.0

def F1_measure(precision_value: float, recall_value: float) -> float:
    """Return the harmonic mean of precision and recall."""
    total = precision_value + recall_value
    return 2.0 * precision_value * recall_value / total if total else 0.0

def F1_star(pq: float, pc: float) -> float:
    """Return the harmonic mean of pair quality and pair completeness."""
    # Same formula as F1, applied to PQ and PC instead of precision and recall.
    return F1_measure(pq, pc)

def fraction_of_comparisons(n_candidates: int, n_listings: int) -> float:
    """Return the number of candidate pairs divided by all possible pairs."""
    total_pairs = comb(n_listings, 2)
    return n_candidates / total_pairs if total_pairs else 0.0

def evaluate_candidates(listings: list[Listing], pairs: set[tuple[int, int]]) -> dict[str, float]:
    """Return the LSH metrics of a candidate set as CSV columns."""
    n_candidates = len(pairs)
    found = count_duplicates_in_pairs(listings, pairs)
    total = total_duplicate_pairs(listings)

    pq = pair_quality(found, n_candidates)
    pc = pair_completeness(found, total)

    return {
        "n_candidates": n_candidates,
        "frac_comparisons": fraction_of_comparisons(n_candidates, len(listings)),
        "PQ": pq,
        "PC": pc,
        "F1_star": F1_star(pq, pc),
    }

def duplicate_counts(
    listings: list[Listing],
    clusters: list[list[Listing]],
    actual_duplicates: int | None = None,
) -> tuple[int, int, int]:
    """Return (TP, FP, FN) for all pairs with the same model_ID within the current split.

    actual_duplicates can be passed when it is already known, so a grid search does
    not count it again for every setting.
    """

    # STEP 1: Group listings by model_ID and count actual duplicate pairs.
    if actual_duplicates is None:
        actual_duplicates = total_duplicate_pairs(listings)

    # STEP 2: Count true and false positives among pairs in each cluster.
    tp = 0
    fp = 0

    for cluster in clusters:
        for left, right in combinations(cluster, 2):
            if left.model_ID == right.model_ID:
                tp += 1
            else:
                fp += 1

    # STEP 3: Actual duplicates missed by the clustering are false negatives.
    fn = actual_duplicates - tp

    return tp, fp, fn

def evaluate_performance(
    listings: list[Listing],
    clusters: list[list[Listing]],
    actual_duplicates: int | None = None,
) -> tuple[float, float, float]:
    """Return (F1, precision, recall) of the clusters against the model_ID labels."""
    tp, fp, fn = duplicate_counts(listings, clusters, actual_duplicates)
    precision_value = precision(tp, fp)
    recall_value = recall(tp, fn)
    F1_value = F1_measure(precision_value, recall_value)

    return F1_value, precision_value, recall_value