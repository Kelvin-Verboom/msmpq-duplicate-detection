"""Implementation of the Multi-component Similarity Method (Bezu et al., 2015).

MSM compares every allowed pair of listings with three similarity components,
turns the combined similarity into a distance, and clusters the listings with
an adapted single-linkage clustering. Listings in one cluster are predicted
duplicates.

With candidate_pairs, only those pairs are inspected and compared, as in MSMP+
(Hartveld et al., 2018). All other pairs get distance infinity.

The pair table holds every pair similarity that does not depend on alpha, beta,
epsilon and mu. It is built once per sample (build_pair_table) and then passed
to grid_scores, select_msm_parameters and score_msm with the table argument, so
a grid search reuses the same similarities for every parameter setting.

In the experiments, the LSH-based methods always build a candidate-only pair
table (build_pair_table with candidate_pairs): similarities are computed for the
eligible candidate pairs only, never for all pairs first. restrict_pair_table is
kept only to verify that this gives exactly the same similarity components as
restricting a complete table.
"""
import re
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from heapq import heapify, heappop, heappush
from time import perf_counter
from typing import NamedTuple

import numpy as np

from data.listing import Listing
from dupe_detection.utils import normalize_text
from experiments.evaluation import evaluate_performance, total_duplicate_pairs

# Print progress messages, at most once per interval for long stages.
SHOW_PROGRESS = True
PROGRESS_INTERVAL_SECONDS = 30

# Words that carry no information in a title (Vandic et al., 2012).
IGNORED_TITLE_WORDS = {"and", "or"}

# Weights of the title fallback score (TMWM, van Bezu et al. 2015).
TITLE_COSINE_WEIGHT = 0.10      # weight of the cosine similarity in the fallback score
TITLE_MODEL_WORD_WEIGHT = 0.40  # weight of the model-word similarity in the fallback score
LEVENSHTEIN_THRESHOLD = 0.5     # maximum distance for two model words to count as "the same word"

# Marks a pair without a usable title score.
NO_TITLE_SCORE = -1.0

# ---------------------------------------------------------------------------
# Progress messages
# ---------------------------------------------------------------------------
def _progress(message: str) -> None:
    """Print a progress message if SHOW_PROGRESS is on."""
    if SHOW_PROGRESS:
        print(f"[MSM] {message}", flush=True)

def _update_progress(stage: str, done: int, total: int, started: float, last_update: float) -> float:
    """Print the elapsed and estimated remaining time, at most once per interval.

    Returns the time of the last printed message.
    """
    if not SHOW_PROGRESS:
        return last_update

    # Print at the end of the stage, or when the interval has passed.
    now = perf_counter()
    if done != total and now - last_update < PROGRESS_INTERVAL_SECONDS:
        return last_update

    elapsed = now - started
    remaining = elapsed * (total - done) / done
    _progress(f"{stage}: {done:,}/{total:,} ({done / total:.1%}) | "
              f"elapsed {timedelta(seconds=round(elapsed))} | "
              f"remaining ~{timedelta(seconds=round(remaining))}")
    return now

# ---------------------------------------------------------------------------
# Small dataclass for MSM parameters
# ---------------------------------------------------------------------------
@dataclass
class MSMParameters:
    """The tunable parameters of MSM."""
    alpha: float    # title cosine threshold: above it, the titles count as identical
    beta: float     # minimum TMWM fallback score for the title component to count
    gamma: float    # minimum q-gram similarity for two feature keys to match
    epsilon: float  # maximum distance at which two clusters still merge
    mu: float       # weight of the title component when it is available

# ---------------------------------------------------------------------------
# String similarity helpers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=32768)
def _qgram_counts(value: str, q: int) -> tuple[Counter, int]:
    """Return the q-grams of a padded string and their total count."""
    # Padding lets the first and last characters appear in q q-grams, like the others.
    padded = "#" * (q - 1) + value + "$" * (q - 1)
    n_qgrams = len(padded) - q + 1
    return Counter(padded[i:i + q] for i in range(n_qgrams)), n_qgrams

@lru_cache(maxsize=131072)
def qgram_similarity(left: str, right: str, q: int = 3) -> float:
    """Return the share of q-grams that two strings have in common (between 0 and 1)."""
    left_counts, n_left = _qgram_counts(left, q)
    right_counts, n_right = _qgram_counts(right, q)

    # A q-gram that occurs twice in one string and once in the other counts once.
    shared = sum(min(count, right_counts[qgram]) for qgram, count in left_counts.items())
    return 2 * shared / (n_left + n_right)

@lru_cache(maxsize=131072)
def normalized_levenshtein_distance(left: str, right: str) -> float:
    """Return the edit distance divided by the length of the longer string (between 0 and 1)."""
    if left == right:
        return 0.0

    # Dynamic programming, one row at a time. previous_row[j] is the distance
    # between the current prefix of left and the first j characters of right.
    previous_row = list(range(len(right) + 1))

    for i, left_char in enumerate(left, start=1):
        current_row = [i]
        for j, right_char in enumerate(right, start=1):
            insertion = current_row[j - 1] + 1
            deletion = previous_row[j] + 1
            substitution = previous_row[j - 1] + int(left_char != right_char)
            current_row.append(min(insertion, deletion, substitution))
        previous_row = current_row

    return previous_row[-1] / max(len(left), len(right))

def clear_similarity_caches() -> None:
    """Empty the caches of the string similarity functions above.

    build_pair_table calls this first, so every pair table is computed from
    scratch and never reuses string similarities computed for another method,
    LSH configuration or sample. The caches only speed up repeated strings
    within one table; clearing them never changes a similarity value.
    """
    _qgram_counts.cache_clear()
    qgram_similarity.cache_clear()
    normalized_levenshtein_distance.cache_clear()

# ---------------------------------------------------------------------------
# Title word helpers
# ---------------------------------------------------------------------------
def title_words(title: str) -> set[str]:
    """Split a title into a set of lowercase words, without 'and' and 'or'."""
    return set(re.findall(r"[^\s,&/-]+", title.lower())) - IGNORED_TITLE_WORDS

def title_cosine_similarity(left: str, right: str) -> float:
    """Return the cosine similarity between the word sets of two titles."""
    left_words = title_words(left)
    right_words = title_words(right)

    if not left_words or not right_words:
        return 0.0

    # For sets, cosine similarity is shared words / sqrt(size left * size right).
    shared = left_words & right_words
    return len(shared) / np.sqrt(len(left_words) * len(right_words))

# ---------------------------------------------------------------------------
# Model word helper
# ---------------------------------------------------------------------------
def extract_model_words(text: str, *, allow_numeric: bool = False) -> set[str]:
    """Return the model words in a text: tokens that contain at least one digit.

    By default, purely numeric tokens ('70') are left out, as in the title model
    words of MSM. With allow_numeric=True they are kept, as in HSM for feature values.
    """
    model_words = set()

    for token in re.split(r"[\s,]+", text.lower()):
        # Remove surrounding punctuation, but keep decimal points inside the token.
        token = token.strip("()[]{}.,;:!?/")

        # A model word contains at least one digit.
        if not re.search(r"[0-9]", token):
            continue

        is_numeric = re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token) is not None
        if allow_numeric or not is_numeric:
            model_words.add(token)

    return model_words

def model_word_overlap(left: set[str], right: set[str]) -> float:
    """Return the overlap of two sets of model words (between 0 and 1)."""
    if not left and not right:
        return 0.0

    shared = len(left & right)
    return shared / len(left | right) # Jaccard similarity

# ---------------------------------------------------------------------------
# Components 1 and 2: matched and unmatched key-value pairs
# ---------------------------------------------------------------------------
# Component 1 compares the values of features whose keys match (key similarity
# above gamma). Component 2 compares the model words in the values of all other
# features. Both depend on gamma, so they are computed together.

class FeatureInfo(NamedTuple):
    """What MSM needs from one feature of a listing."""
    position: int          # position of the key in the listing, to keep the original key order
    value: str             # normalized value, for component 1
    model_words: set[str]  # model words of the value, for component 2

def prepare_features(listings: Sequence[Listing]) -> list[dict[str, FeatureInfo]]:
    """Return, per listing, a dict from feature key to its FeatureInfo."""
    return [
        {
            key: FeatureInfo(position, normalize_text(value), extract_model_words(value, allow_numeric=True))
            for position, (key, value) in enumerate(listing.features.items())
        }
        for listing in listings
    ]

def index_key_matches(listings: Sequence[Listing], lowest_gamma: float) -> dict[str, dict[str, float]]:
    """Return, per feature key, all keys it matches at the lowest gamma, with their similarity."""
    keys = {key for listing in listings for key in listing.features}
    _progress(f"Comparing {len(keys):,} distinct feature keys.")
    normalized = {key: normalize_text(key) for key in keys}

    key_matches = {}
    for left in keys:
        matches = {}
        for right in keys:
            similarity = qgram_similarity(normalized[left], normalized[right])
            if similarity > lowest_gamma:
                matches[right] = similarity
        key_matches[left] = matches

    return key_matches

def feature_components(
    left: dict[str, FeatureInfo],
    right: dict[str, FeatureInfo],
    key_matches: dict[str, dict[str, float]],
    gammas: Sequence[float],
) -> list[tuple[float, float, float]]:
    """Return components 1 and 2 of one pair for every gamma (gammas sorted ascending).

    Per gamma, the tuple holds:
    - the weighted average value similarity of the matched features (component 1),
    - the number of matches divided by the smaller feature count,
    - the model-word overlap of the unmatched features (component 2).
    """
    # STEP 1: Find all key matches at the lowest gamma and score their values once.
    # Keys are visited in their original order, so the sums below are always added
    # up in the same order.
    matches = []
    for left_key, left_info in left.items():
        matching_keys = key_matches[left_key].keys() & right.keys()

        for right_key in sorted(matching_keys, key=lambda key: right[key].position):
            key_similarity = key_matches[left_key][right_key]
            value_similarity = qgram_similarity(left_info.value, right[right_key].value)
            matches.append((left_key, right_key, key_similarity, key_similarity * value_similarity))

    smallest_feature_count = min(len(left), len(right))

    # STEP 2: Apply each gamma to the matches from step 1.
    components = []
    previous_n_selected = None

    for gamma in gammas:
        selected = [match for match in matches if match[2] > gamma]

        # A higher gamma can only remove matches. If none were removed,
        # the components are the same as for the previous gamma.
        if len(selected) != previous_n_selected:
            matched_left = set()
            matched_right = set()
            weighted_sum = 0.0
            weight_sum = 0.0

            # Component 1: key-similarity-weighted average of the value similarities.
            for left_key, right_key, key_similarity, weighted_value in selected:
                matched_left.add(left_key)
                matched_right.add(right_key)
                weighted_sum += weighted_value
                weight_sum += key_similarity

            # Component 2: model words of the features that did not match.
            left_words = set().union(*(left[key].model_words for key in left.keys() - matched_left))
            right_words = set().union(*(right[key].model_words for key in right.keys() - matched_right))

            component = (
                weighted_sum / weight_sum if weight_sum else 0.0,
                len(selected) / smallest_feature_count if smallest_feature_count else 0.0,
                model_word_overlap(left_words, right_words),
            )
            previous_n_selected = len(selected)

        components.append(component)

    return components


# ---------------------------------------------------------------------------
# Component 3: title (TMWM fallback)
# ---------------------------------------------------------------------------
# If the title cosine similarity is above alpha, the title component is 1.
# Otherwise MSM uses a fallback score based on Levenshtein similarities between
# title words and model words. That fallback does not depend on any parameter,
# so it is computed once per pair; alpha and beta are applied later.
def title_fallback_score(left_title: str, right_title: str, cosine: float) -> float:
    """Return the TMWM fallback score of two titles, or NO_TITLE_SCORE.

    NO_TITLE_SCORE means the titles contradict each other: two model words look
    alike but have different numbers ('lc60le' vs 'lc70le'), so they belong to
    different products. It is also returned if a title has no words.
    """
    # STEP 1: Compare the model words of both titles.
    model_word_sum = 0.0
    model_word_weight = 0

    for left_word in extract_model_words(left_title):
        left_numbers = re.findall(r"[0-9]+", left_word)
        left_letters = re.sub(r"[0-9]+", "", left_word)

        for right_word in extract_model_words(right_title):
            right_numbers = re.findall(r"[0-9]+", right_word)
            right_letters = re.sub(r"[0-9]+", "", right_word)

            # Only compare model words whose letter parts look alike.
            if normalized_levenshtein_distance(left_letters, right_letters) >= LEVENSHTEIN_THRESHOLD:
                continue

            # Same letters, different numbers: a different product.
            if left_numbers != right_numbers:
                return NO_TITLE_SCORE

            # Length-weighted similarity of the complete model words.
            pair_weight = len(left_word) + len(right_word)
            model_word_sum += pair_weight * (1.0 - normalized_levenshtein_distance(left_word, right_word))
            model_word_weight += pair_weight

    # STEP 2: Length-weighted average similarity over all pairs of title words.
    left_words = title_words(left_title)
    right_words = title_words(right_title)
    if not left_words or not right_words:
        return NO_TITLE_SCORE

    word_sum = 0.0
    word_weight = 0
    for left_word in left_words:
        for right_word in right_words:
            pair_weight = len(left_word) + len(right_word)
            word_sum += pair_weight * (1.0 - normalized_levenshtein_distance(left_word, right_word))
            word_weight += pair_weight

    score = TITLE_COSINE_WEIGHT * cosine + (1.0 - TITLE_COSINE_WEIGHT) * (word_sum / word_weight)

    # STEP 3: Mix in the model-word similarity if any model words were compared.
    if model_word_weight > 0:
        model_word_similarity = model_word_sum / model_word_weight
        score = TITLE_MODEL_WORD_WEIGHT * model_word_similarity + (1.0 - TITLE_MODEL_WORD_WEIGHT) * score

    return score

# ---------------------------------------------------------------------------
# Pair table: everything that does not depend on alpha, beta, epsilon and mu
# ---------------------------------------------------------------------------
@dataclass
class PairTable:
    """The similarity components of all allowed pairs of one split.

    Pair k consists of listings rows[k] and cols[k], with rows[k] < cols[k].
    Pairs that are not in the table get distance infinity.
    """
    rows: np.ndarray             # first listing of each pair
    cols: np.ndarray             # second listing of each pair
    gammas: list[float]          # the gammas the feature components were computed for
    cosine: np.ndarray           # title cosine similarity, shape (n_pairs,)
    title_fallback: np.ndarray   # TMWM fallback score or NO_TITLE_SCORE, shape (n_pairs,)
    value_similarity: np.ndarray # component 1, shape (n_gammas, n_pairs)
    match_fraction: np.ndarray   # matches / smaller feature count, shape (n_gammas, n_pairs)
    model_word_score: np.ndarray # component 2, shape (n_gammas, n_pairs)
    max_alpha: float             # title_fallback is only computed where cosine <= max_alpha

    @property
    def n_pairs(self) -> int:
        """Return the number of pairs in the table."""
        return len(self.rows)

def normalize_candidate_pairs(
    candidate_pairs: Collection[tuple[int, int]],
    n_listings: int,
) -> list[tuple[int, int]]:
    """Return the candidate pairs as unique pairs (i, j) with i < j, sorted.

    Pairs may be given in either order and more than once; self-pairs (i, i) are
    left out. Sorting keeps the pair order the same in every run.
    """
    pairs = set()
    for i, j in candidate_pairs:
        i, j = int(i), int(j)

        # A candidate index must refer to a listing of this sample.
        if not (0 <= i < n_listings and 0 <= j < n_listings):
            raise ValueError(f"Candidate pair ({i}, {j}) is outside the {n_listings} listings.")

        # A listing is never a duplicate of itself.
        if i == j:
            continue

        pairs.add((min(i, j), max(i, j)))

    return sorted(pairs)

def is_allowed_pair(left: Listing, right: Listing) -> bool:
    """Return whether MSM may compare two listings: different shops and no brand conflict.

    An unknown brand (None) never conflicts.
    """
    different_shop = left.shop != right.shop
    brand_conflict = left.brand is not None and right.brand is not None and left.brand != right.brand
    return different_shop and not brand_conflict

def allowed_pairs(
    listings: Sequence[Listing],
    candidate_pairs: Collection[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the pairs (rows, cols) that MSM may compare, with rows[k] < cols[k].

    A pair is allowed if both listings come from different shops and their brands
    do not conflict. Without candidate_pairs, all pairs of listings are checked
    (standard MSM). With candidate_pairs (index tuples into listings, in either
    order), only those candidate pairs are checked (MSMP+ and MSMP-q), so the
    LSH-based methods never enumerate all pairs.
    """
    # STEP 1: The pairs to check, as (i, j) with i < j in sorted order.
    if candidate_pairs is None:
        rows, cols = np.triu_indices(len(listings), k=1)
        pairs_to_check = list(zip(rows.tolist(), cols.tolist()))
        _progress(f"Applying webshop and brand restrictions to all {len(pairs_to_check):,} listing pairs.")
    else:
        pairs_to_check = normalize_candidate_pairs(candidate_pairs, len(listings))
        _progress(f"Applying webshop and brand restrictions to {len(pairs_to_check):,} candidate pairs.")

    # STEP 2: Keep the pairs from different shops without a brand conflict.
    allowed = [(i, j) for i, j in pairs_to_check if is_allowed_pair(listings[i], listings[j])]
    _progress(f"{len(allowed):,} of {len(pairs_to_check):,} pairs are eligible for MSM.")

    rows = np.array([i for i, _ in allowed], dtype=np.int64)
    cols = np.array([j for _, j in allowed], dtype=np.int64)
    return rows, cols

def build_pair_table(
    listings: Sequence[Listing],
    gammas: Sequence[float],
    max_alpha: float,
    candidate_pairs: Collection[tuple[int, int]] | None = None,
) -> PairTable:
    """Compute the similarity components of every allowed pair, once per split.

    This is the expensive part of MSM. Afterwards, every parameter setting only
    needs cheap array arithmetic (pair_distances) and a clustering run.
    """
    gammas = sorted(gammas)

    # Start from empty string caches, so this table shares no computations with other tables.
    clear_similarity_caches()

    # Both listings must come from different shops, must not have conflicting brands, and the pair must be a candidate.
    rows, cols = allowed_pairs(listings, candidate_pairs)

    # Prepare feature info per listing
    features = prepare_features(listings)

    # Give matching keys at lowest gamma
    key_matches = index_key_matches(listings, gammas[0])

    # Initialize empty similarity matrices.
    n_pairs = len(rows)
    cosine = np.empty(n_pairs)
    title_fallback = np.empty(n_pairs)
    value_similarity = np.empty((len(gammas), n_pairs))
    match_fraction = np.empty((len(gammas), n_pairs))
    model_word_score = np.empty((len(gammas), n_pairs))

    _progress(f"Computing MSM similarity components for {n_pairs:,} eligible pairs.")
    started = last_update = perf_counter()

    for k, (i, j) in enumerate(zip(rows, cols)):
        left, right = listings[i], listings[j]

        # Component 3: the fallback is only needed if cosine is at most some alpha.
        cosine[k] = title_cosine_similarity(left.title, right.title)
        if cosine[k] > max_alpha:
            title_fallback[k] = NO_TITLE_SCORE
        else:
            title_fallback[k] = title_fallback_score(left.title, right.title, cosine[k])

        # Components 1 and 2, for every gamma.
        for g, (value_sim, fraction, overlap) in enumerate(
            feature_components(features[i], features[j], key_matches, gammas)
        ):
            value_similarity[g, k] = value_sim
            match_fraction[g, k] = fraction
            model_word_score[g, k] = overlap

        last_update = _update_progress("Pair similarities", k + 1, n_pairs, started, last_update)

    return PairTable(rows, cols, list(gammas), cosine, title_fallback,
                     value_similarity, match_fraction, model_word_score, max_alpha)

def _pair_keys(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Return one integer per pair (i, j) with i < j, to compare pairs as numbers."""
    low = np.minimum(rows, cols).astype(np.int64)
    high = np.maximum(rows, cols).astype(np.int64)
    return (low << 32) | high

def restrict_pair_table(table: PairTable, candidate_pairs: Collection[tuple[int, int]]) -> PairTable:
    """Return the part of the table whose pairs are candidates.

    candidate_pairs holds index tuples into the listings the table was built on,
    in either order. The result is the same as build_pair_table with these
    candidate_pairs, but without recomputing any similarity.

    Not used by the experiments: the LSH-based methods build candidate-only
    tables instead. Kept to verify that both approaches give the same table.
    """
    if candidate_pairs:
        candidates = np.array(list(candidate_pairs), dtype=np.int64)
        candidate_keys = _pair_keys(candidates[:, 0], candidates[:, 1])
    else:
        candidate_keys = np.empty(0, dtype=np.int64)

    keep = np.isin(_pair_keys(table.rows, table.cols), candidate_keys)

    return PairTable(
        rows=table.rows[keep],
        cols=table.cols[keep],
        gammas=table.gammas,
        cosine=table.cosine[keep],
        title_fallback=table.title_fallback[keep],
        value_similarity=table.value_similarity[:, keep],
        match_fraction=table.match_fraction[:, keep],
        model_word_score=table.model_word_score[:, keep],
        max_alpha=table.max_alpha,
    )

def table_for_grid(
    listings: Sequence[Listing],
    grid: Sequence[MSMParameters],
    candidate_pairs: Collection[tuple[int, int]] | None = None,
    table: PairTable | None = None,
) -> PairTable:
    """Return the pair table to score a grid with: the given table (restricted to the
    candidates, if any), or a new table built for the grid."""
    gammas = sorted({params.gamma for params in grid})
    max_alpha = max(params.alpha for params in grid)

    if table is None:
        return build_pair_table(listings, gammas, max_alpha, candidate_pairs)

    # A shared table must cover every gamma and alpha of the grid.
    missing = set(gammas) - set(table.gammas)
    if missing:
        raise ValueError(f"The pair table has no feature components for gamma {sorted(missing)}.")
    if max_alpha > table.max_alpha:
        raise ValueError(f"The pair table was built for alpha <= {table.max_alpha}, not {max_alpha}.")

    return table if candidate_pairs is None else restrict_pair_table(table, candidate_pairs)

# ---------------------------------------------------------------------------
# Combining the components into distances
# ---------------------------------------------------------------------------
def pair_distances(table: PairTable, alpha: float, beta: float, gamma: float, mu: float) -> np.ndarray:
    """Return the distance (1 - similarity) of every pair in the table for one setting.

    With a title score:    sim = theta1 * value_sim + theta2 * model_words + mu * title
    Without a title score: sim = theta1 * value_sim + theta2 * model_words
    theta1 is the match fraction, scaled by (1 - mu) when the title counts.
    """
    g = table.gammas.index(gamma)
    value_sim = table.value_similarity[g]
    fraction = table.match_fraction[g]
    model_words = table.model_word_score[g]

    # STEP 1: Title score: 1 above alpha, else the fallback if it is above beta.
    title = np.where(
        table.cosine > alpha,
        1.0,
        np.where(table.title_fallback > beta, table.title_fallback, NO_TITLE_SCORE),
    )

    # STEP 2: Combined similarity, with and without the title.
    theta_1 = (1 - mu) * fraction
    with_title = theta_1 * value_sim + ((1 - mu) - theta_1) * model_words + mu * title
    without_title = fraction * value_sim + (1 - fraction) * model_words

    # STEP 3: Use the version that fits each pair, and turn similarity into distance.
    return 1 - np.where(title == NO_TITLE_SCORE, without_title, with_title)


# ---------------------------------------------------------------------------
# Clustering: adapted single linkage
# ---------------------------------------------------------------------------
def clusters_at_cutoffs(
    listings: Sequence[Listing],
    rows: np.ndarray,
    cols: np.ndarray,
    distances: np.ndarray,
    epsilons: Sequence[float],
) -> Iterator[tuple[float, list[list[Listing]]]]:
    """Yield (epsilon, clusters) for each epsilon in ascending order.

    Single linkage always merges the two closest clusters. A lower epsilon just
    stops earlier in the same sequence of merges, so one run serves all epsilons.

    Adapted: if two clusters contain any pair with distance infinity (same shop,
    brand conflict, or not a candidate), their distance stays infinity, so they
    never merge.
    """
    n = len(listings)

    # STEP 1: Distance matrix. Pairs that are not in the table stay infinity.
    matrix = np.full((n, n), np.inf)
    matrix[rows, cols] = matrix[cols, rows] = distances

    # STEP 2: Every listing starts as its own cluster, keyed by its index.
    clusters = {i: [listing] for i, listing in enumerate(listings)}

    # STEP 3: A min-heap of mergeable pairs (distance, i, j), smallest distance first.
    # Pairs above the largest epsilon can never merge, so they are left out.
    largest = epsilons[-1]
    keep = distances <= largest
    heap = list(zip(distances[keep].tolist(), rows[keep].tolist(), cols[keep].tolist()))
    heapify(heap)

    # STEP 4: Merge the closest pair until the next one is above epsilon.
    for epsilon in epsilons:
        while heap and heap[0][0] <= epsilon:
            distance, i, j = heappop(heap)

            # Skip outdated entries: a cluster was merged away, or its distance changed.
            if i not in clusters or j not in clusters or matrix[i, j] != distance:
                continue

            # Merge cluster j into cluster i.
            clusters[i].extend(clusters.pop(j))

            # New distance to every other cluster: the smaller of the two old distances,
            # unless either is infinity (then the merged cluster inherits infinity).
            old_i = matrix[i]
            old_j = matrix[j]
            merged = np.where(np.isinf(old_i) | np.isinf(old_j), np.inf, np.minimum(old_i, old_j))

            # Add the changed distances to the heap; outdated entries are skipped later.
            for k in np.flatnonzero((merged != old_i) & (merged <= largest)):
                heappush(heap, (merged[k], min(i, k), max(i, k)))

            # Store the new distances; cluster j no longer exists.
            matrix[i, :] = matrix[:, i] = merged
            matrix[j, :] = matrix[:, j] = np.inf

        # Copy, because the next epsilon keeps merging into the same lists.
        yield epsilon, [members.copy() for members in clusters.values()]

# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------
def grid_scores(
    listings: list[Listing],
    grid: list[MSMParameters],
    candidate_pairs: Collection[tuple[int, int]] | None = None,
    table: PairTable | None = None,
) -> list[tuple[float, float, float]]:
    """Return (F1, precision, recall) for every parameter setting in the grid, in grid order.

    With table, the similarities come from that pair table (built on these listings)
    instead of being computed again; candidate_pairs then restricts the table.
    """

    # Step 0: Start progress printing. A single setting (the final test evaluation)
    # only gets one short message instead of grid search progress.
    split_started = perf_counter()
    is_grid_search = len(grid) > 1
    if is_grid_search:
        _progress(f"Scoring {len(grid):,} parameter settings on {len(listings):,} listings.")
    else:
        _progress(f"Clustering {len(listings):,} listings with the selected parameters.")

    # STEP 1: The pair table stores all q-gram and Levenshtein similarities that do
    # not depend on any of the parameters: shared, or computed once for all gammas.
    table = table_for_grid(listings, grid, candidate_pairs, table)

    # The number of actual duplicate pairs is the same for every setting.
    actual_duplicates = total_duplicate_pairs(listings)

    # STEP 2: Group the settings that differ only in epsilon; they share one clustering run.
    epsilons_per_setting: dict[tuple[float, float, float, float], set[float]] = {}
    for params in grid:
        key = (params.alpha, params.beta, params.gamma, params.mu)
        epsilons_per_setting.setdefault(key, set()).add(params.epsilon)

    n_settings = sum(len(epsilons) for epsilons in epsilons_per_setting.values())
    if is_grid_search:
        _progress(f"Starting {len(epsilons_per_setting):,} clustering runs covering {n_settings:,} settings.")
    started = last_update = perf_counter()

    # STEP 3: Per group, compute the distances, cluster, and score every epsilon.
    scores = {}
    for (alpha, beta, gamma, mu), epsilons in epsilons_per_setting.items():
        distances = pair_distances(table, alpha, beta, gamma, mu)
        for epsilon, clusters in clusters_at_cutoffs(listings, table.rows, table.cols, distances, sorted(epsilons)):
            scores[alpha, beta, gamma, mu, epsilon] = evaluate_performance(listings, clusters, actual_duplicates)
        if is_grid_search:
            last_update = _update_progress("Grid settings scored", len(scores), n_settings, started, last_update)

    if is_grid_search:
        _progress(f"Finished the grid search in {timedelta(seconds=round(perf_counter() - split_started))}.")

    # STEP 4: Return the scores in the order of the grid.
    return [scores[p.alpha, p.beta, p.gamma, p.mu, p.epsilon] for p in grid]

def score_msm(
    listings: Sequence[Listing],
    params: MSMParameters,
    candidate_pairs: Collection[tuple[int, int]] | None = None,
    table: PairTable | None = None,
) -> dict[str, float]:
    """Run MSM with one parameter setting on a split and score the predicted clusters."""
    F1_value, precision_value, recall_value = grid_scores(listings, [params], candidate_pairs, table)[0]
    return {"F1": F1_value, "precision": precision_value, "recall": recall_value}

def select_msm_parameters(
    train: list[Listing],
    grid: list[MSMParameters],
    candidate_pairs: Collection[tuple[int, int]] | None = None,
    table: PairTable | None = None,
) -> MSMParameters:
    """Select the MSM parameter setting with the highest in-bag F1. Used by every method."""
    if len(grid) == 1:
        return grid[0]

    scores = grid_scores(train, grid, candidate_pairs, table)
    best = max(range(len(scores)), key=lambda i: scores[i][0])
    return grid[best]