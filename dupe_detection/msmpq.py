"""Implementation of MSMP-q: Multi-component Similarity Method with Pre-selection on model-word q-grams.

MSMP-q uses the model words of MSMP+ (Hartveld et al., 2018), but splits every model
word into its character q-grams before MinHash. Two listings whose model words differ
only partly, such as '1080p' in a title and '1080' in a feature value, or a model
number with a different suffix, then still share tokens.
"""
from collections.abc import Sequence
from functools import partial

from data.listing import Listing
from dupe_detection.msmp_plus import TokenFunction, msmp_plus_model_words

def word_qgrams(word: str, q: int) -> set[str]:
    """Return the character q-grams of one word. Example (q = 3): '1080p' -> {'108', '080', '80p'}.

    A word shorter than q has no q-grams, so it is kept as a whole token: '65' -> {'65'}.
    A word of exactly length q is its own single q-gram.
    """
    if len(word) <= q:
        return {word}
    return {word[start:start + q] for start in range(len(word) - q + 1)}

def msmpq_qgrams(listings: Sequence[Listing], q: int = 3) -> list[set[str]]:
    """Return, per listing, the set of q-grams of its MSMP+ model words.

    Element i belongs to listings[i], so its index is the same index LSH uses in the candidate pairs.
    """
    if q < 1:
        raise ValueError(f"q must be at least 1, got {q}.")

    # STEP 1: The MSMP+ model words of every listing (Hartveld et al., 2018, Algorithm 1).
    model_words = msmp_plus_model_words(listings)

    # STEP 2: Replace every model word by its q-grams.
    qgram_sets = []
    for words in model_words:
        qgrams = set()
        for word in words:
            qgrams |= word_qgrams(word, q)
        qgram_sets.append(qgrams)

    return qgram_sets

def msmpq_token_fn(q: int) -> TokenFunction:
    """Return the token function of MSMP-q for one q, to pass as token_fn to the LSH functions.

    q only changes these LSH tokens. The q-gram similarity inside MSM (msm.qgram_similarity)
    always keeps its own q = 3.
    """
    return partial(msmpq_qgrams, q=q)
