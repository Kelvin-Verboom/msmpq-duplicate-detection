"""Append experimental results to experiments/results.csv, one row per method x bootstrap x LSH setting."""
import csv
from pathlib import Path

# The results file, stored next to this file.
RESULTS_PATH = Path(__file__).resolve().with_name("results.csv")

# One row per method x bootstrap x LSH setting. Standard MSM has one row per bootstrap.
CSV_COLUMNS = [
    # Identification of the run and the row.
    "run_id",                         # timestamp YYYYMMDD-HHMMSS of the start of the run
    "design_version",                 # experimental design the row was produced with
    "method",                         # MSM, MSMP+, MSMP-q3, MSMP-q4 or MSMP-q5
    "q",                              # q-gram size of MSMP-q, empty for MSM and MSMP+
    "bootstrap",                      # bootstrap index, starting at 0

    # Configuration of the run, the same in every row, to check completeness and compatibility.
    "n_bootstraps",                   # requested number of bootstraps of the run
    "bootstrap_seed",                 # seed of the bootstrap generator
    "lsh_seed",                       # base LSH seed; bootstrap i uses lsh_seed + i
    "n_hashes",                       # MinHash signature length
    "lsh_settings",                   # all (b, r) of the run, written as "bxr;bxr;..."
    "q_values",                       # all q of the run, written as "3;4;5"
    "duplicate_tolerance",            # relative tolerance of the bootstrap acceptance criterion
    "original_duplicate_proportion",  # duplicate proportion of the full data set

    # LSH setting, empty for standard MSM.
    "b", "r", "threshold",

    # Bootstrap sample.
    "n_train", "n_test",
    "train_duplicate_proportion", "test_duplicate_proportion",

    # LSH preselection metrics on the test sample (before the webshop and brand restrictions).
    "n_candidates",                   # unique LSH candidate pairs (all pairs for standard MSM)
    "n_compared",                     # eligible test pairs for which MSM computed similarities
    "frac_comparisons", "PC", "PQ", "F1_star",

    # Final duplicate detection metrics on the test sample.
    "F1", "precision", "recall",

    # MSM parameters selected on the training sample.
    "alpha", "beta", "gamma", "epsilon", "mu",
]

def append_results(rows: list[dict], path: Path = RESULTS_PATH) -> None:
    """Append rows to the CSV file, writing the header only when the file is new.

    A file with a different header comes from an older experimental design. It is
    never rewritten or mixed with new rows: an error asks to move it away first.
    """
    # Create the folder if it does not exist yet.
    path.parent.mkdir(parents=True, exist_ok=True)

    # Check the header of an existing file.
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="", encoding="utf-8") as file:
            existing_columns = next(csv.reader(file), [])

        if existing_columns != CSV_COLUMNS:
            raise ValueError(
                f"{path} has a different set of columns, so it was written by an older "
                f"experimental design. Rename or move that file and run the experiment again; "
                f"a new results file is then created."
            )
        write_header = False
    else:
        write_header = True

    with path.open("a", newline="", encoding="utf-8") as file:
        # restval: missing columns become empty cells.
        # Unknown keys raise an error, so a typo in a column name is caught immediately.
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, restval="")

        if write_header:
            writer.writeheader()
        writer.writerows(rows)
