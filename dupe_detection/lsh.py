"""MinHash signatures and LSH, implemented from scratch (Leskovec et al., Mining of Massive Datasets)."""
from collections.abc import Sequence
from itertools import groupby, combinations

import numpy as np

# Represent binary matrix as list of places where entries are non-zero.
def sparse_matrix_representation(token_sets: list[set[str]]) -> tuple[list[np.ndarray], int]:
    """Return, per column (listing), the rows where its binary vector has a 1, and the number of rows."""
    # We sort the tokens to ensure equal row numbers across different runs.
    sorted_tokens = sorted(set.union(*token_sets))

    vocabulary = {token: row for row, token in enumerate(sorted_tokens)}
    rows_per_column = [np.array(sorted(vocabulary[token] for token in tokens), dtype=np.int64)
                       for tokens in token_sets]

    return rows_per_column, len(vocabulary)

# Helper functions for creating hash_functions
def _is_prime(number: int) -> bool:
    """Return whether a number is prime, by trial division."""
    if number < 2:
        return False
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            return False
        divisor += 1
    return True

def _next_prime(number: int) -> int:
    """Return the smallest prime larger than number. Example: 4359 -> 4363"""
    candidate = number + 1
    while not _is_prime(candidate):
        candidate += 1
    return candidate

def draw_hash_functions(n_hashes: int, n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw n_hashes random hash functions h_i(r) = (a_i + b_i * r) mod p."""
    rng = np.random.default_rng(seed)
    p = _next_prime(n_rows)
    a = rng.integers(0, p, size=n_hashes, dtype=np.int64)  # 0 <= a < p
    b = rng.integers(1, p, size=n_hashes, dtype=np.int64)  # 1 <= b < p, never 0
    return a, b, p

# MinHash signature matrix
def minhash(rows_per_column: list[np.ndarray], a: np.ndarray, b: np.ndarray, p: int) -> np.ndarray:
    """Return the signature matrix M of shape (n_hashes, n_columns), following slide 38 of lecture on LSH.

    M[i, c] is the smallest h_i(r) over the rows r where column c has a 1.
    A column without any 1 keeps the start value p, which no hash value reaches.
    """
    n_columns = len(rows_per_column)

    # STEP 1: Start every slot M(i, c) at "infinity". Every hash value is below p,
    # so p works as infinity while M stays an integer matrix.
    signature = np.full((len(a), n_columns), p, dtype=np.int64)

    # STEP 2 (slide 40): The data is given per column (listing), but slide 38 runs
    # over rows. So list every (row, column) pair that holds a 1 and sort the pairs
    # by row; then each h_i(r) is computed only once per row.
    ones = sorted((int(row), column) for column, rows in enumerate(rows_per_column) for row in rows)

    # STEP 3 (slide 38): Go through the rows once.
    for row, pairs in groupby(ones, key=lambda pair: pair[0]):
        # Compute h_i(r) for every hash function i at once.
        hash_values = (a + b * row) % p

        # For every column c with a 1 in row r, keep the smaller of M(i, c) and h_i(r).
        for _, column in pairs:
            np.minimum(signature[:, column], hash_values, out=signature[:, column])

    return signature

def minhash_signature(token_sets: list[set[str]], n_hashes: int, seed: int) -> np.ndarray:
    """Return the MinHash signature matrix of a list of token sets, shape (n_hashes, n_sets)."""
    rows_per_column, n_rows = sparse_matrix_representation(token_sets)
    a, b, p = draw_hash_functions(n_hashes, n_rows, seed)
    return minhash(rows_per_column, a, b, p)


# Choosing b and r
def candidate_probability(similarity: float | np.ndarray, b: int, r: int) -> float | np.ndarray:
    """Return the probability that a pair with this Jaccard similarity becomes a candidate."""
    return 1 - (1 - similarity ** r) ** b

def approximate_threshold(b: int, r: int) -> float:
    """Approximate the similarity where the S-curve is steepest, t = (1/b)^(1/r)."""
    return (1 / b) ** (1 / r)

def band_settings(n_hashes: int) -> list[tuple[int, int]]:
    """Return every (b, r) that fits in the signature: r from 1 to n_hashes, b = n_hashes // r."""
    return [(n_hashes // r, r) for r in range(1, n_hashes + 1)]

def tune_bands(
    n_hashes: int,
    target_similarity: float,
    false_negative_weight: float = 2.0,
    n_points: int = 1001,
) -> tuple[int, int]:
    """Return the (b, r) whose S-curve best separates pairs above and below the target similarity."""
    similarities = np.linspace(0.0, 1.0, n_points)
    above = similarities > target_similarity
    step = similarities[1] - similarities[0]

    best_setting, best_error = None, np.inf
    for b, r in band_settings(n_hashes):
        probability = candidate_probability(similarities, b, r)

        # Similar pairs that are missed, and dissimilar pairs that become candidates.
        missed = np.sum(1 - probability[above]) * step
        extra = np.sum(probability[~above]) * step
        error = false_negative_weight * missed + extra

        if error < best_error:
            best_setting, best_error = (b, r), error

    return best_setting

def tuned_settings(
    n_hashes: int,
    target_similarities: Sequence[float],
    false_negative_weight: float = 2.0,
) -> list[tuple[int, int]]:
    """Return the tuned (b, r) for each target similarity, without duplicates, from many to few candidates."""
    settings = {tune_bands(n_hashes, target, false_negative_weight) for target in target_similarities}
    # Sorted by r: a small r gives many candidates, a large r gives few.
    return sorted(settings, key=lambda setting: setting[1])

# LSH: bands and buckets
def lsh_candidates(signature: np.ndarray, b: int, r: int) -> set[tuple[int, int]]:
    """Return all pairs (i, j), i < j, whose signatures are equal in at least one band.

    The signature matrix is split into b bands of r rows. Within a band, columns
    with exactly the same r values share a bucket. Indices refer to the columns of
    the signature, so to the listings list the signature was computed from.
    """
    n_hashes, n_columns = signature.shape
    if b * r > n_hashes:
        raise ValueError(f"b * r = {b * r} is larger than the {n_hashes} signature rows.")

    candidates = set()

    for band in range(b):
        # STEP 1: The r rows of this band, one row per column (listing).
        band_values = signature[band * r:(band + 1) * r].T

        # STEP 2: Columns with the same band values share a bucket. The band values
        # themselves are the bucket key, so different bands never collide.
        buckets: dict[tuple[int, ...], list[int]] = {}
        for column in range(n_columns):
            buckets.setdefault(tuple(band_values[column].tolist()), []).append(column)

        # STEP 3: Every pair within a bucket is a candidate. Columns were added in
        # increasing order, so combinations() gives pairs with i < j.
        for members in buckets.values():
            if len(members) > 1:
                candidates.update(combinations(members, 2))

    return candidates