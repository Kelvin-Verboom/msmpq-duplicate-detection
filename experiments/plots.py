"""Generate the ten figures from experiments/results.csv.

The script uses the most recent COMPLETE experimental run in the CSV: every
bootstrap of that run has a standard MSM row and one row per LSH configuration for
MSMP+ and for MSMP-q with q = 3, 4 and 5. Runs are never combined.

Main figures (MSMP+ and the MSMP-q variant with the highest average test F1):
    pair_completeness.png, pair_quality.png, f1_star.png, f1_score.png
Sensitivity analysis (MSMP-q with q = 3, 4 and 5):
    q_sensitivity_pair_completeness.png, q_sensitivity_pair_quality.png,
    q_sensitivity_f1_star.png, q_sensitivity_f1_score.png
2x2 overviews of the four metrics (PQ and PC on top, F1* and F1 below):
    results_standard.png (main methods), results_sensitivity.png (q = 3, 4 and 5)

Every point is one LSH configuration (b, r), averaged over the bootstraps on both
axes. Standard MSM is drawn as a horizontal benchmark line in the F1 figures.

Usage, from the project root:
    python -m experiments.plots
"""
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # the figures are only saved to files, so no display is needed
import matplotlib.pyplot as plt
import pandas as pd

from experiments.experiments import DESIGN_VERSION, MSM_METHOD, MSMP_PLUS_METHOD, Q_VALUES, msmpq_method
from experiments.results_export import RESULTS_PATH

# ---------------------------------------------------------------------------
# Figure settings
# ---------------------------------------------------------------------------
FIGURES_DIR = Path(__file__).resolve().with_name("figures")
DPI = 300
FIGURE_SIZE = (6.5, 4.2)  # inches

# PQ and F1* are only informative at low fractions of comparisons, so these
# figures use a logarithmic horizontal axis. PC and F1 use a linear axis from 0 to 1.
LOG_X_METRICS = {"PQ", "F1_star"}

# Default matplotlib colours (tab10). The colours are assigned once per run, in
# method_styles(), so every method keeps the same colour and line style in every
# figure: MSMP+ is blue, the selected MSMP-q variant orange and the other MSMP-q
# variants get the next default colours. Line styles keep the methods apart
# without relying on colour alone.
DEFAULT_COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]
MSMP_PLUS_COLOR = DEFAULT_COLORS[0]   # blue
SELECTED_Q_COLOR = DEFAULT_COLORS[1]  # orange
OTHER_Q_COLORS = DEFAULT_COLORS[2:]   # green, red, ...
MSMP_PLUS_LINESTYLE = "--"       # dashed
SELECTED_Q_LINESTYLE = "-"        # solid
OTHER_Q_LINESTYLES = [":", "-."]  # dotted, dash-dot
LINE_WIDTH = 1.6
LEGEND_HANDLE_LENGTH = 3.5  # long enough to show every line style in the legend
# Every legend gets a thin, opaque box so lines behind it do not show through.
LEGEND_FRAME = {"frameon": True, "fancybox": False, "framealpha": 1.0, "edgecolor": "black"}
# Standard MSM benchmark line; zorder 1 puts it behind the method lines (zorder 2).
MSM_STYLE = {"color": "black", "linestyle": "-", "linewidth": 0.9, "zorder": 1}

# Font sizes of the axis labels, tick labels and legends.
LABEL_SIZE = 9
TICK_SIZE = 8
LEGEND_SIZE = 8
OVERVIEW_LEGEND_SIZE = 8
OVERVIEW_TITLE_SIZE = 10

# Legends are always on the right, at the top or bottom where the curves leave room:
# PC and F1 rise with the fraction of comparisons, PQ and F1* fall.
LEGEND_LOCATIONS = {"PC": "lower right", "PQ": "upper right", "F1_star": "upper right", "F1": "lower right"}

OVERVIEW_SIZE = (10, 7.6)  # inches
OVERVIEW_PANEL_ASPECT = 0.76  # panel height / width
# Panel order of the overviews: log-scale metrics on the left and linear metrics on
# the right, so each column shares the same type of horizontal axis.
OVERVIEW_METRICS = ["PQ", "PC", "F1_star", "F1"]

# Metric columns in the CSV and their axis labels.
METRIC_LABELS = {
    "PC": "Pair completeness",
    "PQ": "Pair quality",
    "F1_star": "F1*-measure",
    "F1": "F1-measure",
}

# Small titles above the panels of the overview figures, in panel order.
OVERVIEW_TITLES = {
    "PC": "Pair Completeness",
    "PQ": "Pair Quality",
    "F1_star": r"$F_1^*$-score",
    "F1": r"$F_1$-score",
}

# Columns that must have a value in every row of a complete run.
REQUIRED_METRICS = ["frac_comparisons", "PC", "PQ", "F1_star", "F1", "precision", "recall"]

def method_label(method: str) -> str:
    """Return the legend label of a method, e.g. 'MSMPQ (q = 4)'."""
    for q in Q_VALUES:
        if method == msmpq_method(q):
            return f"MSMPQ (q = {q})"
    if method == MSM_METHOD:
        return "Standard MSM (all pairs)"
    return method

def method_styles(best_q: int) -> dict[str, dict]:
    """Return the colour and line style of every method, given the selected q."""
    styles = {MSMP_PLUS_METHOD: {"color": MSMP_PLUS_COLOR, "linestyle": MSMP_PLUS_LINESTYLE}}
    other_colors, other_linestyles = iter(OTHER_Q_COLORS), iter(OTHER_Q_LINESTYLES)
    for q in Q_VALUES:
        if q == best_q:
            styles[msmpq_method(q)] = {"color": SELECTED_Q_COLOR, "linestyle": SELECTED_Q_LINESTYLE}
        else:
            styles[msmpq_method(q)] = {"color": next(other_colors), "linestyle": next(other_linestyles)}
    return styles

# ---------------------------------------------------------------------------
# Loading the results and selecting the run
# ---------------------------------------------------------------------------
def load_results(path: Path = RESULTS_PATH) -> pd.DataFrame:
    """Read the results CSV, or raise a clear error if it does not exist."""
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run 'python -m experiments.experiments' first.")
    return pd.read_csv(path, dtype={"run_id": str, "method": str, "design_version": str,
                                    "lsh_settings": str, "q_values": str})

def parse_lsh_settings(text: str) -> list[tuple[int, int]]:
    """Turn '600x2;300x2' into [(600, 2), (300, 2)]."""
    settings = []
    for item in text.split(";"):
        b, r = item.split("x")
        settings.append((int(b), int(r)))
    return settings

def row_key(row: pd.Series) -> tuple:
    """Return (method, bootstrap, b, r) of one row; b and r are None for standard MSM."""
    b = None if pd.isna(row["b"]) else int(row["b"])
    r = None if pd.isna(row["r"]) else int(row["r"])
    return row["method"], int(row["bootstrap"]), b, r

def run_problems(run_rows: pd.DataFrame) -> list[str]:
    """Return why a run is incomplete or incompatible; an empty list means the run is complete."""
    # STEP 1: Same experimental design and one configuration for the whole run.
    if (run_rows["design_version"] != DESIGN_VERSION).any():
        return [f"design version differs from {DESIGN_VERSION}"]
    for column in ["n_bootstraps", "lsh_settings", "q_values"]:
        if run_rows[column].nunique(dropna=False) != 1:
            return [f"inconsistent values in column {column}"]

    n_bootstraps = int(run_rows["n_bootstraps"].iloc[0])
    lsh_settings = parse_lsh_settings(run_rows["lsh_settings"].iloc[0])
    q_values = [int(value) for value in str(run_rows["q_values"].iloc[0]).split(";")]
    if q_values != Q_VALUES:
        return [f"q values {q_values} differ from {Q_VALUES}"]

    problems = []

    # STEP 2: The requested number of distinct bootstraps.
    bootstraps = sorted(int(value) for value in run_rows["bootstrap"].unique())
    if bootstraps != list(range(n_bootstraps)):
        problems.append(f"bootstraps {bootstraps} instead of 0 to {n_bootstraps - 1}")

    # STEP 3: Exactly one row per expected method x bootstrap x configuration.
    expected = set()
    for bootstrap in range(n_bootstraps):
        expected.add((MSM_METHOD, bootstrap, None, None))
        for method in [MSMP_PLUS_METHOD] + [msmpq_method(q) for q in Q_VALUES]:
            for b, r in lsh_settings:
                expected.add((method, bootstrap, b, r))

    counts = Counter(row_key(row) for _, row in run_rows.iterrows())
    missing = expected - set(counts)
    unexpected = set(counts) - expected
    duplicated = [key for key, count in counts.items() if count > 1]
    if missing:
        problems.append(f"{len(missing)} missing method-bootstrap-configuration rows")
    if unexpected:
        problems.append(f"{len(unexpected)} unexpected rows")
    if duplicated:
        problems.append(f"{len(duplicated)} duplicated rows")

    # STEP 4: Every metric must have a value.
    if run_rows[REQUIRED_METRICS].isna().any().any():
        problems.append("missing metric values")

    return problems

def select_latest_complete_run(results: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Return the run ID and rows of the most recent complete and compatible run.

    run_id is a timestamp YYYYMMDD-HHMMSS, so sorting the strings sorts the runs by time.
    """
    for run_id in sorted(results["run_id"].unique(), reverse=True):
        run_rows = results[results["run_id"] == run_id]
        problems = run_problems(run_rows)
        if not problems:
            return run_id, run_rows
        print(f"Skipping run {run_id}: " + "; ".join(problems) + ".")

    raise ValueError("No complete experimental run with the current design was found in the results CSV. "
                     "Run 'python -m experiments.experiments' (or '--n_bootstraps 1' for a demonstration).")

def select_best_q(run_rows: pd.DataFrame) -> int:
    """Return the q of the MSMP-q variant with the highest average test F1.

    The average is taken over all bootstraps and all LSH configurations of the run,
    with equal weight for every row. On a tie, the smaller q is selected. This is a
    descriptive comparison of the evaluated test results.
    """
    best_q, best_f1 = None, None
    print("Average test F1 over all bootstraps and LSH configurations:")
    for q in sorted(Q_VALUES):
        average_f1 = run_rows.loc[run_rows["method"] == msmpq_method(q), "F1"].mean()
        print(f"  MSMP-q (q = {q}): {average_f1:.4f}")
        # Strictly greater, so a tie keeps the smaller q.
        if best_f1 is None or average_f1 > best_f1:
            best_q, best_f1 = q, average_f1

    print(f"Selected q for the main figures: {best_q}")
    return best_q

# ---------------------------------------------------------------------------
# Averaging
# ---------------------------------------------------------------------------
def average_per_setting(run_rows: pd.DataFrame, method: str, metric: str) -> pd.DataFrame:
    """Average the fraction of comparisons and a metric over the bootstraps, per (b, r) of one method.

    Returns one row per (b, r), sorted by the average fraction of comparisons. The
    bootstrap F1 and F1* values are averaged directly (no harmonic mean of averages).
    """
    rows = run_rows[run_rows["method"] == method]
    return (
        rows.groupby(["b", "r"], as_index=False)
        .agg(frac_comparisons=("frac_comparisons", "mean"), value=(metric, "mean"))
        .sort_values("frac_comparisons")
    )

def msm_mean(run_rows: pd.DataFrame, metric: str) -> float:
    """Return the bootstrap average of a metric for standard MSM (all pairs)."""
    return float(run_rows.loc[run_rows["method"] == MSM_METHOD, metric].mean())

# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def draw_metric(ax: plt.Axes, run_rows: pd.DataFrame, methods: list[str], styles: dict[str, dict],
                metric: str, show_legend: bool = True, show_xlabel: bool = True) -> None:
    """Draw one metric against the fraction of comparisons for the given LSH methods on ax.

    F1 also gets standard MSM as a horizontal benchmark line.
    show_legend and show_xlabel switch off the legend and the x-axis title (used in the overviews).
    """
    y_values = []

    # STEP 1: One line per method; each vertex is one LSH configuration.
    for method in methods:
        averages = average_per_setting(run_rows, method, metric)
        style = styles[method]
        ax.plot(averages["frac_comparisons"], averages["value"], color=style["color"],
                linestyle=style["linestyle"], linewidth=LINE_WIDTH, label=method_label(method))
        y_values += list(averages["value"])

    # STEP 2: Standard MSM as benchmark line (F1 only).
    if metric == "F1":
        benchmark = msm_mean(run_rows, metric)
        y_values.append(benchmark)
        ax.axhline(benchmark, label=f"{method_label(MSM_METHOD)}, F1 = {benchmark:.3f}", **MSM_STYLE)

    # STEP 3: Axes. PQ and F1* use a log scale to show the low-comparison region.
    if metric in LOG_X_METRICS:
        smallest = run_rows.loc[run_rows["method"].isin(methods), "frac_comparisons"]
        smallest = smallest[smallest > 0].min()
        ax.set_xscale("log")
        ax.set_xlim(smallest / 1.5, 1.3)
        xlabel = "Fraction of comparisons (logarithmic scale)"
    else:
        ax.set_xlim(0, 1.02)
        xlabel = "Fraction of comparisons"
    if show_xlabel:
        ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)

    top = max(y_values) if y_values else 1.0
    ax.set_ylim(0, 1.02 if metric == "PC" else min(1.0, top * 1.15) or 1.0)
    ax.set_ylabel(METRIC_LABELS[metric], fontsize=LABEL_SIZE)

    ax.grid(False)
    ax.tick_params(labelsize=TICK_SIZE)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    if show_legend:
        ax.legend(loc=LEGEND_LOCATIONS[metric], **LEGEND_FRAME, fontsize=LEGEND_SIZE,
                  handlelength=LEGEND_HANDLE_LENGTH)

def plot_metric(run_rows: pd.DataFrame, methods: list[str], styles: dict[str, dict],
                metric: str, path: Path) -> None:
    """Plot one metric for the given methods in its own figure and save it as PNG."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    draw_metric(ax, run_rows, methods, styles, metric)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, format="png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path.name}")

def plot_overview(run_rows: pd.DataFrame, methods: list[str], styles: dict[str, dict], path: Path) -> None:
    """Plot the four metrics as panels in a 2x2 grid and save it as PNG.

    PQ and PC on top, F1* and F1 at the bottom, so each column shares the same type
    of horizontal axis; only the bottom row has x-axis titles. Each panel has a small
    title such as '(a) Pair Quality'. One legend with every line of the
    figure is placed in the bottom-right panel.
    """
    fig, axes = plt.subplots(2, 2, figsize=OVERVIEW_SIZE)
    for index, (letter, ax, metric) in enumerate(zip("abcd", axes.flat, OVERVIEW_METRICS)):
        draw_metric(ax, run_rows, methods, styles, metric, show_legend=False, show_xlabel=index >= 2)
        ax.set_box_aspect(OVERVIEW_PANEL_ASPECT)
        ax.set_title(f"({letter}) {OVERVIEW_TITLES[metric]}", color="black", fontsize=OVERVIEW_TITLE_SIZE)

    # One legend in the bottom-right panel, with every distinct entry of all four panels.
    entries = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(label, handle)
    axes[1, 1].legend(entries.values(), entries.keys(), loc=LEGEND_LOCATIONS["F1"], **LEGEND_FRAME,
                      fontsize=OVERVIEW_LEGEND_SIZE, handlelength=LEGEND_HANDLE_LENGTH)

    fig.tight_layout()
    fig.savefig(path, dpi=DPI, format="png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path.name}")

def print_summary(run_rows: pd.DataFrame) -> None:
    """Print the averages behind the figures, one line per method x (b, r)."""
    lsh_rows = run_rows.dropna(subset=["b", "r"])
    averages = (
        lsh_rows.groupby(["method", "b", "r"], as_index=False)
        [["frac_comparisons", "PC", "PQ", "F1_star", "F1"]].mean()
        .sort_values(["method", "frac_comparisons"], ascending=[True, False])
    )
    averages[["b", "r"]] = averages[["b", "r"]].astype(int)
    print(averages.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nStandard MSM: F1 {msm_mean(run_rows, 'F1'):.4f}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def create_figures(results_path: Path = RESULTS_PATH, figures_dir: Path = FIGURES_DIR) -> list[Path]:
    """Select the latest complete run, select the best q and save all ten figures."""
    results = load_results(results_path)
    run_id, run_rows = select_latest_complete_run(results)
    n_bootstraps = int(run_rows["n_bootstraps"].iloc[0])
    print(f"Selected run {run_id} with {n_bootstraps} bootstrap(s).\n")

    print_summary(run_rows)
    print()
    best_q = select_best_q(run_rows)
    styles = method_styles(best_q)

    figures_dir.mkdir(parents=True, exist_ok=True)
    main_methods = [MSMP_PLUS_METHOD, msmpq_method(best_q)]
    q_methods = [msmpq_method(q) for q in Q_VALUES]

    # (metric, file name stem)
    figures = [
        ("PC", "pair_completeness"),
        ("PQ", "pair_quality"),
        ("F1_star", "f1_star"),
        ("F1", "f1_score"),
    ]

    print(f"\nSaving figures to {figures_dir}")
    paths = []
    for metric, stem in figures:
        path = figures_dir / f"{stem}.png"
        plot_metric(run_rows, main_methods, styles, metric, path)
        paths.append(path)

    for metric, stem in figures:
        path = figures_dir / f"q_sensitivity_{stem}.png"
        plot_metric(run_rows, q_methods, styles, metric, path)
        paths.append(path)

    for methods, stem in [(main_methods, "results_standard"), (q_methods, "results_sensitivity")]:
        path = figures_dir / f"{stem}.png"
        plot_overview(run_rows, methods, styles, path)
        paths.append(path)

    print(f"Saved {len(paths)} figures.")
    return paths

def main() -> None:
    try:
        create_figures()
    except (FileNotFoundError, ValueError) as error:
        # A missing results file or no complete run: a clear message instead of a traceback.
        raise SystemExit(f"Error: {error}")

if __name__ == "__main__":
    main()
