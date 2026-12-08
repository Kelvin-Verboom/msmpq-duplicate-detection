"""Load the grouped TV JSON and prepare listings and evaluation labels."""
import re
import json
from pathlib import Path
from difflib import SequenceMatcher

from data.listing import Listing

# The TV data set, stored next to this file.
DATA_PATH = Path(__file__).resolve().with_name("TVs-all-merged.json")

# TV brands from Wikipedia's "List of television manufacturers", the same source as Hartveld et al. (2018).
# Link: https://en.wikipedia.org/wiki/List_of_television_manufacturers (Issued on 28 November 2026).
# Names are lowercased and written as the title tokenizer sees them ("Bang & Olufsen" -> "bang olufsen").
WIKIPEDIA_BRANDS = (
    "acer", "admiral", "aga", "aiwa", "akai", "alba", "amstrad", "andrea",
    "apex", "apple", "arcam", "arise", "audiovox", "avegon", "awa", "baird",
    "bang olufsen", "beko", "benq", "binatone", "blaupunkt", "bpl",
    "brionvega", "bush", "canadian general electric", "cello", "changhong",
    "chimei", "compal", "conar", "conrac", "continental edison", "cossor",
    "craig", "crosley", "curtis mathes", "daewoo", "dell", "delmonico",
    "dumont", "durabrand", "durastar", "dynatron", "ekco", "electrohome",
    "element", "emerson", "emi", "english electric", "farnsworth",
    "ferguson", "ferranti", "finlux", "fisher", "fujitsu", "funai",
    "geloso", "general electric", "goodmans", "google", "gradiente",
    "graetz", "grundig", "haier", "hallicrafters", "hannspree", "heathkit",
    "hinari", "hisense", "hitachi", "hoffman", "itel", "itt", "jensen",
    "jvc", "kec", "kenmore", "kent", "kloss", "kogan", "kolin",
    "kolster brandes", "konka", "lanix", "lg", "lloyds", "loewe", "luxor",
    "magnavox", "marantz", "marconiphone", "matsui", "memorex", "metz",
    "micromax", "mitsubishi", "mivar", "motorola", "muntz", "murphy", "nec",
    "nokia", "nordmende", "onida", "orion", "packard bell", "panasonic",
    "pensonic", "philco", "philips", "pioneer", "planar", "polaroid",
    "polytron", "proline", "proscan", "pye", "pyle", "quasar", "radioshack",
    "radiowealth", "rauland borg", "rca", "realistic", "rediffusion",
    "saba", "salora", "samsung", "sansui", "sanyo", "schneider", "seiki",
    "seleco", "setchell carlson", "setron", "sharp", "siemens", "singer",
    "skyworth", "sony", "soyo", "stromberg carlson", "supersonic",
    "sylvania", "symphonic", "tandy", "tanin", "tatung", "tcl", "technics",
    "teco", "teleavia", "telefunken", "teletronics", "thomson", "thorn",
    "toshiba", "tp vision", "tpv", "ultra", "union", "vestel", "videocon",
    "videoton", "vizio", "vu", "walton", "westinghouse",
    "white westinghouse", "xiaomi", "zanussi", "zenith", "zonda",
)

# Brands missing from Wikipedia that the data only names in the title, not in a brand feature.
# Most are retailer house brands (for example, Insignia and Dynex are Best Buy's).
HOUSE_BRANDS = (
    "avue", "azend", "coby", "contex", "curtisyoung", "dynex", "elite",
    "gpx", "hiteker", "insignia", "naxa", "sunbritetv", "venturer", "viore",
)

TV_BRANDS = WIKIPEDIA_BRANDS + HOUSE_BRANDS

# Spelling variants found in the brand features of the data.
BRAND_ALIASES = {
    "jvc tv": "jvc",
    "lg electronics": "lg",
    "pansonic": "panasonic",   # typo in one listing
    "sceptre inc": "sceptre",
}


# ---------------------------------------------------------------------------
# Step 1: fix characters
# ---------------------------------------------------------------------------
# Some shops use typographic quotes and dashes ("65”", "–"), and some text was
# saved with the wrong encoding: "cd/m²" became "cd/mÂ²", and "™" became "\x99".
CHARACTER_MAP = str.maketrans({
    "\u201c": '"', "\u201d": '"', "\u2033": '"',   # “ ” ″  -> "
    "\u2018": "'", "\u2019": "'", "\u2032": "'",   # ‘ ’ ′  -> '
    "\u2013": "-", "\u2014": "-",                  # – —    -> -
    "\u00a0": " ",                                 # non-breaking space -> space
    "\u00c2": None, "\x99": None,                  # mojibake -> delete
})

def fix_characters(text: str) -> str:
    """Replace typographic characters and remove mojibake."""
    return text.translate(CHARACTER_MAP)

# ---------------------------------------------------------------------------
# Step 2a: packed diagonals in titles
# ---------------------------------------------------------------------------
# Best Buy titles lost the separators of mixed numbers: '28-1/2" Diag.' became '2812" Diag.'.
# 3 to 6 digits followed by " and then "diag". The lookahead (?=...) checks for
# "diag" without including it in the match, so only '2812"' is replaced.
PACKED_DIAGONAL = re.compile(r'\b(\d{3,6})"(?=\s*diag)', re.IGNORECASE)

# The advertised class size, e.g. '29" Class' -> 29.
CLASS_SIZE = re.compile(r'\b(\d{1,3}(?:\.\d+)?)"\s*class', re.IGNORECASE)

def _format_number(value: float) -> str:
    """Write a number with at most three decimals and no trailing zeros (28.500 -> '28.5')."""
    return f"{value:.3f}".rstrip("0").rstrip(".")

def _fraction_candidates(digits: str) -> list[float]:
    """Return every reading of packed digits as whole + numerator / denominator.
    Example: '2812' -> [2 + 8/12, 28 + 1/2] = [2.667, 28.5]
    """
    candidates = []

    # The whole part has 1, 2 or 3 digits.
    for whole_len in (1, 2, 3):
        whole = digits[:whole_len]
        rest = digits[whole_len:]

        # Split the remaining digits into a numerator and a denominator.
        for split in range(1, len(rest)):
            numerator = rest[:split]
            denominator = rest[split:]

            # A denominator never starts with 0.
            if denominator.startswith("0"):
                continue

            # The fraction part must lie between 0 and 1.
            if 0 < int(numerator) < int(denominator):
                candidates.append(int(whole) + int(numerator) / int(denominator))

    return candidates

def _unpack_diagonal(digits: str, class_size: float | None) -> float | None:
    """Pick the reading of packed digits that fits the class size."""
    candidates = _fraction_candidates(digits)
    if not candidates:
        return None

    # No class size in the title: assume a two-digit screen size.
    if class_size is None:
        two_digit = [c for c in candidates if 10 <= c < 100]
        return two_digit[0] if two_digit else None

    # The measured diagonal lies within one inch of the class size.
    plausible = [c for c in candidates if abs(c - class_size) < 1]
    if not plausible:
        return None
    return min(plausible, key=lambda c: abs(c - class_size))

def rebuild_title_fractions(title: str) -> str:
    """Restore packed diagonals in titles."""
    # Find the class size once per title.
    class_match = CLASS_SIZE.search(title)
    class_size = float(class_match.group(1)) if class_match else None

    def replace(match: re.Match) -> str:
        value = _unpack_diagonal(match.group(1), class_size)
        # Keep the original text if no reading fits.
        return f'{_format_number(value)}"' if value is not None else match.group(0)

    # re.sub calls replace() for every match and inserts what it returns.
    return PACKED_DIAGONAL.sub(replace, title)

# ---------------------------------------------------------------------------
# Step 2b: mixed numbers in feature values
# ---------------------------------------------------------------------------
# Mixed numbers such as '28-1/2' or '4 4/5'. The lookbehind (?<!...) and lookahead
# (?!...) prevent matches inside ratios such as '3/2-3/3'.
MIXED_NUMBER = re.compile(r"(?<![\d./])(\d+)[- ](\d+)/(\d+)(?![\d/])")

def rebuild_mixed_numbers(text: str) -> str:
    """Write mixed numbers as decimals."""
    def replace(match: re.Match) -> str:
        whole, numerator, denominator = (int(group) for group in match.groups())

        # Only proper fractions (between 0 and 1); otherwise keep the text.
        if not 0 < numerator < denominator:
            return match.group(0)
        return _format_number(whole + numerator / denominator)

    return MIXED_NUMBER.sub(replace, text)

# ---------------------------------------------------------------------------
# Step 3: normalize inch and hertz, inspired by Hartveld et al. 2018
# ---------------------------------------------------------------------------
# Two apostrophes are a common stand-in for the inch mark: '32''' -> '32"'.
DOUBLE_APOSTROPHE = re.compile(r"''")

# A number, optional spaces or hyphen, then " or inch/inches: '29"', '27 inches', '32-inch'.
# (?![a-z]) stops 'inch' from matching the start of a longer word.
INCH = re.compile(r'(\d+(?:\.\d+)?)\s*-?\s*(?:"|inch(?:es)?(?![a-z]))', re.IGNORECASE)

# One apostrophe directly after a number is also an inch mark in this data
# ('46'', '45.9' Diagonal'). No TV dimension in the data is given in feet.
APOSTROPHE_INCH = re.compile(r"(\d+(?:\.\d+)?)'(?![a-z0-9])", re.IGNORECASE)

# A number, optional spaces or hyphen, then hertz or hz: '120 Hz', '60Hz', '240-Hertz'.
HERTZ = re.compile(r"(\d+)\s*-?\s*(?:hertz|hz)\b", re.IGNORECASE)

# A normalized unit glued to the next word gets a space: '31.5inchDiagonal' -> '31.5inch Diagonal'.
GLUED_UNIT = re.compile(r"(\d(?:inch|hz))(?=[A-Za-z])")

def normalize_units(text: str) -> str:
    """Write every inch and hertz variant as "inch" and "hz"."""
    # The order matters: '' must become " before INCH looks for ".
    text = DOUBLE_APOSTROPHE.sub('"', text)
    text = INCH.sub(r"\1inch", text)
    text = APOSTROPHE_INCH.sub(r"\1inch", text)
    text = HERTZ.sub(r"\1hz", text)
    return GLUED_UNIT.sub(r"\1 ", text)

# ---------------------------------------------------------------------------
# Step 4: round screen sizes to whole inches
# ---------------------------------------------------------------------------
# Shops write the same screen size as '28.5inch' or '29inch', so screen sizes are
# rounded. Only screen sizes: product dimensions such as width keep their precision.
INCH_VALUE = re.compile(r"(\d+(?:\.\d+)?)inch")

# Feature keys that hold a screen size.
SCREEN_SIZE_KEY = re.compile(r"screen size|display size|diagonal|size class")

def _round_half_up(value: float) -> int:
    """Round .5 upwards (Python's round() would turn 64.5 into 64)."""
    return int(value + 0.5)

def round_inches(text: str) -> str:
    """Round every "<number>inch" to the nearest whole inch, half up."""
    return INCH_VALUE.sub(lambda m: f"{_round_half_up(float(m.group(1)))}inch", text)

# ---------------------------------------------------------------------------
# Step 5: remove hyphens inside model numbers
# ---------------------------------------------------------------------------
# Shops write model numbers with or without hyphens: 'LC-60LE857U' and 'LC60LE857U'.
# A token of letters and digits with hyphens inside it, e.g. 'LC-60LE857U' or '3-D'.
HYPHENATED_TOKEN = re.compile(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b")

# A number range with an optional unit, e.g. '100-240V'. Joining it would create
# a wrong number ('100240V'), so these tokens keep their hyphen.
NUMBER_RANGE = re.compile(r"\d+(?:\.\d+)?-\d+(?:\.\d+)?[a-z]*", re.IGNORECASE)

def join_alphanumeric_hyphens(text: str) -> str:
    """Drop hyphens inside tokens that mix letters and digits."""
    def replace(match: re.Match) -> str:
        token = match.group(0)

        # Keep number ranges such as '100-240V'.
        if NUMBER_RANGE.fullmatch(token):
            return token

        # Only join tokens with both letters and digits; '3-D' joins, 'Blu-Ray' does not.
        has_letter = any(char.isalpha() for char in token)
        has_digit = any(char.isdigit() for char in token)
        return token.replace("-", "") if has_letter and has_digit else token

    return HYPHENATED_TOKEN.sub(replace, text)

# ---------------------------------------------------------------------------
# Step 6: clean feature keys
# ---------------------------------------------------------------------------
def clean_key(key: str) -> str:
    """Strip whitespace and trailing colons from a feature key and lowercase it."""
    return key.strip().rstrip(":").strip().lower()

# ---------------------------------------------------------------------------
# Loading and listing creation
# ---------------------------------------------------------------------------
def load_data(path: str | Path = DATA_PATH) -> dict[str, list[dict]]:
    """Load the JSON file, which maps model IDs to lists of webshop records."""
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)

def extract_brand(record: dict, similarity_threshold: float = 0.88) -> str | None:
    """Return the brand from the brand feature, or else infer it from the title.

    The brand is read from the raw record, not the cleaned one: the brand lists
    above are written as the brands appear in the raw data.
    """
    # STEP 1: Use the brand feature if the listing has one.
    features_by_key = {clean_key(key): value for key, value in record["featuresMap"].items()}

    for key in ("brand", "brand name"):
        value = features_by_key.get(key, "")
        brand = " ".join(re.findall(r"[a-z0-9]+", value.lower()))

        # Skip empty and placeholder values; map spelling variants to one name.
        if brand and brand not in {"n a", "na", "unknown", "none"}:
            return BRAND_ALIASES.get(brand, brand)

    # STEP 2: Otherwise, search the title for a known brand.
    title_words = re.findall(r"[a-z0-9]+", record["title"].lower())
    best_brand = None
    best_score = similarity_threshold

    for start in range(len(title_words)):
        for brand in TV_BRANDS:
            # Compare the brand with as many title words as the brand has.
            n_words = len(brand.split())
            candidate = " ".join(title_words[start:start + n_words])

            # An exact match wins; the first one in the title is used.
            if candidate == brand:
                return brand

            # Fuzzy matching only for brands longer than 3 characters,
            # and never against model-number tokens (which contain digits).
            if len(brand) <= 3 or any(char.isdigit() for char in candidate):
                continue

            # Keep the most similar brand above the threshold (catches typos).
            score = SequenceMatcher(None, brand, candidate).ratio()
            if score > best_score:
                best_brand = brand
                best_score = score

    return best_brand

def create_listings(data: dict[str, list[dict]], clean: bool = True) -> list[Listing]:
    """Return the flat list of listings with their original model IDs.

    With clean=True, titles and feature values go through the cleaning steps in
    the order below. The brand is always extracted from the raw record.
    """
    listings: list[Listing] = []

    for records in data.values():
        for record in records:
            title = record["title"]
            features = record["featuresMap"].copy()

            if clean:
                # --- Title -------------------------------------------------------
                title = fix_characters(title)                 # Step 1: characters
                title = rebuild_title_fractions(title)        # Step 2a: '2812"' -> '28.5"'
                title = normalize_units(title)                # Step 3: inch / hz
                title = round_inches(title)                   # Step 4: titles only contain screen sizes
                title = join_alphanumeric_hyphens(title)      # Step 5: 'LC-60LE857U' -> 'LC60LE857U'

                # --- Features ----------------------------------------------------
                cleaned_features: dict[str, str] = {}
                for key, value in features.items():
                    key = clean_key(fix_characters(key))      # Steps 1 and 6: characters, key format
                    value = fix_characters(value)             # Step 1: characters
                    value = rebuild_mixed_numbers(value)      # Step 2b: '28-1/2"' -> '28.5"'
                    value = normalize_units(value)            # Step 3: inch / hz
                    if SCREEN_SIZE_KEY.search(key):
                        value = round_inches(value)           # Step 4: screen sizes only
                    value = join_alphanumeric_hyphens(value)  # Step 5: model-number hyphens

                    # Keep the first value if two keys become identical after cleaning.
                    cleaned_features.setdefault(key, value)
                features = cleaned_features

            listings.append(
                Listing(
                    model_ID=record["modelID"],
                    shop=record["shop"],
                    title=title,
                    features=features,
                    brand=extract_brand(record),
                )
            )

    return listings

def prepare_full_data(path: str | Path = DATA_PATH, clean: bool = True) -> list[Listing]:
    """Load the JSON file and convert every record to a Listing."""
    data = load_data(path)
    return create_listings(data, clean=clean)