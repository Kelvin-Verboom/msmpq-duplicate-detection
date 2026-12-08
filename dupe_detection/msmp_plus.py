"""Implementation of MSMP+ (Hartveld et al., 2018)."""
import re
from collections.abc import Callable, Sequence

import numpy as np

from data.listing import Listing
from dupe_detection.lsh import approximate_threshold, lsh_candidates, minhash_signature
from experiments.evaluation import evaluate_candidates

# Regex from Hartveld et al. (2018).
TITLE_MODEL_WORD = re.compile(r"[a-zA-Z0-9]*(?:[0-9]+[^0-9, ]+|[^0-9, ]+[0-9]+)[a-zA-Z0-9]*")
VALUE_MODEL_WORD = re.compile(r"\d+(?:\.\d+)?[a-zA-Z]+|\d+(?:\.\d+)?")
NUMERIC_PART = re.compile(r"\d+(?:\.\d+)?")

BRACKETS = "()[]{}" #

def title_model_words(text: str) -> set[str]:
    """Return the model words in a text, using the title regex of MSMP+."""
    model_words = set()

    for match in TITLE_MODEL_WORD.finditer(text.lower()):
        # Remove brackets around the model word: '(46inch' -> '46inch'.
        word = match.group(0).strip(BRACKETS)

        # Keep it only if it is still a model word. '(2012' becomes '2012', which
        # is purely numeric and was only a model word because of its bracket.
        if TITLE_MODEL_WORD.fullmatch(word):
            model_words.add(word)

    return model_words

def value_model_words(value: str) -> set[str]:
    """Return the numeric parts of the value model words in one feature value."""
    model_words = set()

    for token in value.lower().split():
        # The whole token must be a value model word (the ^...$ in the paper).
        if VALUE_MODEL_WORD.fullmatch(token):
            model_words.add(NUMERIC_PART.match(token).group(0))

    return model_words

def listing_model_words(listing: Listing, all_title_model_words: set[str]) -> set[str]:
    """Return the MSMP+ model words of one listing.

    A listing gets:
    1. the model words of its own title,
    2. every title model word of the data set that occurs in its feature values,
    3. the value model words of its feature values.
    """
    # Rule 1: model words of the own title.
    model_words = title_model_words(listing.title)

    for value in listing.features.values():
        # Rule 2: title model words that occur in this value.
        model_words |= title_model_words(value) & all_title_model_words

        # Rule 3: numeric parts of the value model words.
        model_words |= value_model_words(value)

    return model_words

def msmp_plus_model_words(listings: Sequence[Listing]) -> list[set[str]]:
    """Return, per listing, the set of MSMP+ model words (Hartveld et al., 2018, Algorithm 1).
    Element i belongs to listings[i], so its index is the same index LSH uses in the candidate pairs.
    """
    # STEP 1: Collect the title model words of all listings.
    all_title_model_words = set()
    for listing in listings:
        all_title_model_words |= title_model_words(listing.title)

    # STEP 2: Build the set of model words of every listing.
    return [listing_model_words(listing, all_title_model_words) for listing in listings]


# ---------------------------------------------------------------------------
# LSH pre-selection and MSM on the candidates
# ---------------------------------------------------------------------------
# A token function turns a list of listings into one token set per listing.
# MSMP+ uses msmp_plus_model_words; MSMP-q passes the q-grams of those model words (msmpq.py).
TokenFunction = Callable[[Sequence[Listing]], list[set[str]]]

def msmp_plus_signature(
    listings: Sequence[Listing],
    n_hashes: int,
    seed: int,
    token_fn: TokenFunction = msmp_plus_model_words,
) -> np.ndarray:
    """Return the MinHash signature matrix of a split, shape (n_hashes, len(listings)).

    Column i belongs to listings[i], so the LSH candidate pairs index into listings.
    """
    token_sets = token_fn(listings)

    # A listing without tokens would get a signature column of only "infinity",
    # and so share every bucket with every other listing without tokens. A token
    # of its own keeps it out of all buckets.
    token_sets = [tokens if tokens else {f"__no_tokens_{i}__"} for i, tokens in enumerate(token_sets)]

    return minhash_signature(token_sets, n_hashes, seed)

def _check_settings(settings: Sequence[tuple[int, int]], n_hashes: int) -> None:
    """Raise an error before any work is done if a (b, r) does not fit in the signature."""
    for b, r in settings:
        if b * r > n_hashes:
            raise ValueError(f"(b, r) = ({b}, {r}) needs {b * r} rows, but n_hashes = {n_hashes}.")

def lsh_curve(
    listings: Sequence[Listing],
    settings: Sequence[tuple[int, int]],
    n_hashes: int,
    seed: int,
    token_fn: TokenFunction = msmp_plus_model_words,
) -> list[dict]:
    """Return the LSH metrics (PQ, PC, F1*, fraction of comparisons) of one split for every (b, r).

    One signature is computed per split and every (b, r) uses its first b * r
    rows, so all settings share the same hash functions. Not used by the main
    experiment, which calls msmp_plus_signature and lsh_candidates directly.
    """
    _check_settings(settings, n_hashes)

    # STEP 1: One signature for the whole split.
    signature = msmp_plus_signature(listings, n_hashes, seed, token_fn)

    # STEP 2: Candidates and PQ, PC, F1* for every (b, r).
    rows = []
    for b, r in settings:
        candidates = lsh_candidates(signature, b, r)
        metrics = evaluate_candidates(listings, candidates)  # n_candidates, frac_comparisons, PQ, PC, F1_star

        rows.append({
            "b": b,
            "r": r,
            "threshold": approximate_threshold(b, r),
            **metrics,
        })

    return rows
