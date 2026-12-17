"""Aggregates every benchmark's results/<name>-<body>.json into a markdown
comparison table (one per body, always) and a single bar chart (if
matplotlib is available) comparing both bodies at once - currently
`neuromechfly` (a fly) and `g1` (a Unitree G1 humanoid; see
../preprocessing/README.md for how its assets are generated). Every result
JSON carries a `"body"` field; this script groups by it and writes
`comparison.{pdf,svg}` with each library's bar replaced by a NeuroMechFly/G1
pair, plus `comparison-logx.{pdf,svg}`, the same chart with a log-scale x axis
and half-width panels.

Only `formulation: "whole-tree"` results are compared here - results
solving the body's actual problem (floating base + every limb/keypoint,
jointly). Any result with a different `formulation` (e.g. a fixed-base,
single-chain-only library that can't be reformulated to solve the whole-tree
problem) is excluded entirely, not just visually de-emphasized, and listed
separately in the printed table.

Usage (with devtools-pyenv/'s shared venv active):

    python plot_comparison.py
"""

import json
import math
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Every library's solve is capped at this many iterations per frame.
MAX_ITERATIONS_PER_SOLVE = 10

# Padding past the widest bar's tip, as a fraction of that bar's value -
# leaves room for that bar's value label.
XLIM_PAD = 1.15
# Same as XLIM_PAD, for the log-x chart: a multiplicative pad is a fixed
# distance on a log axis, so it needs to be larger there.
LOG_XLIM_PAD = 4.0

# Width of each panel's axes (inches) in the linear-x chart; the log-x chart's
# panels are half as wide. Margins are fixed in inches so that halving the
# panel width doesn't also squeeze the library labels.
PANEL_WIDTH = 5.84
LEFT_MARGIN = 1.92
RIGHT_MARGIN = 0.24

# One column, one row per metric: fixed-iteration latency, then mean latency,
# then single-thread throughput, then multi-thread throughput. Fixed-iteration
# latency comes first because it compares the same amount of work per frame:
# the libraries' early-stopping rules differ (RBDL's and KDL's can't be made to
# match FlexIK's), so mean latency partly reflects those rules.
# "scale" converts the raw JSON units (us, fps) to the panel's own axis unit
# (ms, kFPS); a bar under 1 (in that unit) instead displays its label in
# "small_unit" (us, FPS) - see format_value - without changing the bar's
# own length, which always stays in the panel's one fixed axis unit.
METRICS = [
    {
        "key": "single_frame_latency_max_us",
        "title": f"Single-frame latency (fixed {MAX_ITERATIONS_PER_SOLVE} iterations)",
        "xlabel": "Latency (ms)",
        "unit": "ms",
        "small_unit": "μs",
        "scale": 1e-3,
        "row": 0,
    },
    {
        "key": "single_frame_latency_us",
        "title": "Mean single-frame latency (with early stopping)",
        "xlabel": "Latency (ms)",
        "unit": "ms",
        "small_unit": "μs",
        "scale": 1e-3,
        "row": 1,
    },
    {
        "key": "single_thread_throughput_fps",
        "title": "Throughput (sequential frames, single thread)",
        "xlabel": "Throughput (kFPS)",
        "unit": "kFPS",
        "small_unit": "FPS",
        "scale": 1e-3,
        "row": 2,
    },
    {
        "key": "multi_thread_throughput_fps",
        "title": "Throughput (sequential frames, 8 threads)",
        "xlabel": "Throughput (kFPS)",
        "unit": "kFPS",
        "small_unit": "FPS",
        "scale": 1e-3,
        "row": 3,
    },
]

# Explicit display order (not alphabetical): FlexIK first, then the other
# libraries, with language variants of the same library grouped together.
ORDER = [
    "flexik-rust",
    "flexik-cpp",
    "flexik-python",
    "pinocchio-cpp-f32",
    "pinocchio-cpp",
    "pinocchio",
    "rbdl",
    "rbdl-python",
    "kdl",
]
DISPLAY_NAMES = {
    "flexik-rust": "FlexIK (Rust)",
    "flexik-python": "FlexIK (Python)",
    "flexik-cpp": "FlexIK (C++)",
    "kdl": "KDL",
    "pinocchio": "Pinocchio (Python)",
    "pinocchio-cpp": "Pinocchio (C++, f64)",
    "pinocchio-cpp-f32": "Pinocchio (C++, f32)",
    "rbdl": "RBDL (C++)",
    "rbdl-python": "RBDL (Python)",
}
# Bar color now encodes which body a bar belongs to (every library's bar
# pair uses the same two colors); FlexIK is instead called out via
# HIGHLIGHT_COLOR, FLEXIK_ALPHA/OTHER_ALPHA, and bold text below, since it
# no longer has a color of its own.
NEUROMECHFLY_COLOR = "#4051b5"
G1_COLOR = "#2fb170"
# Background band behind FlexIK's bars (its 3 language variants, 2 bars -
# one per body - each), since color no longer distinguishes it. zorder=0,
# entirely behind the (zorder=3) bars, so it only ever shows through the
# gaps between and around them.
HIGHLIGHT_COLOR = "#ffec3d"
HIGHLIGHT_ALPHA = 0.3
# FlexIK's bars are fully opaque; every other library's are dimmed, one
# more way (besides HIGHLIGHT_COLOR and bold text) that FlexIK stands out.
FLEXIK_ALPHA = 1.0
OTHER_ALPHA = 0.5
TEXT_NUMBER_FONTSIZE = 8
# Open Sans isn't bundled with matplotlib (unlike DejaVu Sans, its default);
# fetched on demand into fonts/ (gitignored, not vendored) rather than
# assumed installed system-wide - see register_fonts().
FONT_FAMILY = "Open Sans"
FONTS_DIR = Path(__file__).resolve().parent / "fonts"

# Every result JSON has a "body" field (see ../preprocessing/README.md for
# g1, ../scripts/generate_fixtures.py for neuromechfly); used as each
# printed table's section header.
BODY_TITLES = {
    "neuromechfly": "NeuroMechFly (42 limb DOFs)",
    "g1": "Unitree G1 (29-DOF humanoid)",
}
# Shorter labels for the chart legend's two entries (title-appropriate
# detail belongs in BODY_TITLES above instead).
LEGEND_LABELS = {
    "neuromechfly": "NeuroMechFly (42 DOFs)",
    "g1": "G1 humanoid (29 DOFs)",
}


def load_results():
    all_results = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        # flexik-scaling.json is a list of weak-scaling data points (see
        # plot_scaling.py), not a single-library result - skip it here.
        # errors-<body>.json is plot_2d_comparison.py's own per-keypoint
        # fit-residual distribution data (no "name"/"formulation" keys),
        # not a per-library result either - skip that too. So is
        # flexik-rust-2d-xyview-<body>.json (an "observation" override of
        # flexik-rust's own 3D result, also only used by
        # plot_2d_comparison.py) - without this it'd show up here as a
        # second, indistinguishable "flexik-rust" row.
        if isinstance(data, dict) and "name" in data and "observation" not in data:
            all_results.append(data)
    included = [r for r in all_results if r.get("formulation") == "whole-tree"]
    excluded = [r for r in all_results if r not in included]
    included.sort(
        key=lambda r: ORDER.index(r["name"]) if r["name"] in ORDER else len(ORDER)
    )
    return included, excluded


def group_by_body(results):
    groups = {}
    for r in results:
        groups.setdefault(r.get("body", "neuromechfly"), []).append(r)
    return groups


def print_table(results, excluded):
    if not results:
        print(
            f"No whole-tree results found in {RESULTS_DIR}. Run the benchmarks first."
        )
        return

    header = ["library"] + [m["title"] for m in METRICS]
    rows = []
    for r in results:
        row = [r["name"]]
        for m in METRICS:
            value = r.get(m["key"])
            row.append("--" if value is None else f"{value:,.1f}")
        rows.append(row)

    widths = [max(len(row[i]) for row in [header] + rows) for i in range(len(header))]
    print(" | ".join(h.ljust(w) for h, w in zip(header, widths, strict=True)))
    print("-|-".join("-" * w for w in widths))
    for row in rows:
        print(" | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))

    if excluded:
        names = ", ".join(r["name"] for r in excluded)
        print(
            f"\nExcluded (different, easier problem - fixed base, per-leg, tip-only, not "
            f"comparable to the whole-tree rows above): {names}. See their own "
            f"../extern/<name>/README.md."
        )

    notes = [(r["name"], r["notes"]) for r in results if r.get("notes")]
    if notes:
        print("\nNotes:")
        for name, note in notes:
            print(f"  {name}: {note}")


def round_sig(value, sig=3):
    """Rounds to `sig` significant digits - e.g. round_sig(6405, 3) == 6410,
    round_sig(0.1498, 3) == 0.15."""
    if value == 0:
        return 0.0
    exponent = math.floor(math.log10(abs(value)))
    decimals = sig - 1 - exponent
    factor = 10**decimals
    return round(value * factor) / factor


def format_value(value, unit=None, small_unit=None, sig=3):
    """Fixed-point, never scientific, no thousand separator, no parens,
    rounded to `sig` significant digits - e.g. '6.41 ms' or '32.9 kFPS',
    never '1.06e+04' or '6,405.2'.

    If `small_unit` is given and `value` is under 1 (in `unit`), displays in
    `small_unit` instead (x1000) - e.g. '110 μs' rather than '0.110 ms' -
    purely a label readability choice; the bar's own length stays in `unit`
    regardless."""
    if small_unit and unit and abs(value) < 1:
        value, unit = value * 1000, small_unit
    rounded = round_sig(value, sig)
    if rounded == 0:
        text = "0"
    else:
        decimals = max(0, sig - 1 - math.floor(math.log10(abs(rounded))))
        text = f"{rounded:.{decimals}f}"
    return f"{text} {unit}" if unit else text


def despine(ax, hidden=("top", "right")):
    for side in hidden:
        ax.spines[side].set_visible(False)


def register_fonts():
    """Registers the locally-fetched Open Sans TTFs with matplotlib's font
    manager, if present, and returns the font family list (Open Sans if
    found, DejaVu Sans otherwise) to assign to `rcParams["font.family"]`. Not
    vendored - fetch once with:

        mkdir -p fonts
        curl -sL -o fonts/OpenSans-Regular.ttf \\
            "https://fonts.gstatic.com/s/opensans/v44/memSYaGs126MiZpBA-UvWbX2vVnXBbObj2OVZyOOSr4dVJWUgsjZ0C4n.ttf"
        curl -sL -o fonts/OpenSans-Bold.ttf \\
            "https://fonts.gstatic.com/s/opensans/v44/memSYaGs126MiZpBA-UvWbX2vVnXBbObj2OVZyOOSr4dVJWUgsg-1y4n.ttf"
    """
    import matplotlib.font_manager as fm

    ttfs = list(FONTS_DIR.glob("OpenSans-*.ttf"))
    if not ttfs:
        print(
            f"({FONT_FAMILY} not found under {FONTS_DIR} - falling back to DejaVu Sans; see register_fonts()'s docstring to fetch it)"
        )
        return ["DejaVu Sans"]
    for ttf in ttfs:
        fm.fontManager.addfont(str(ttf))
    return [FONT_FAMILY]


def setup_style():
    """Sets matplotlib rcParams for Illustrator-editable PDF output: fonts are
    embedded as TrueType (Type 42), so text stays editable text rather than
    Type 3 glyph procedures or outlined paths."""
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = register_fonts()
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def save_chart(fig, out_stem):
    """Saves `fig` as `<out_stem>.pdf` (for editing in Illustrator) and
    `<out_stem>.svg` (for the docs site), with clipping disabled on every
    artist, so the PDF contains no clip masks (which Illustrator turns into clip
    groups wrapping every element). Callers must keep their data within the
    axes limits, since nothing clips it anymore."""
    for artist in fig.findobj():
        artist.set_clip_on(False)
    for suffix in (".pdf", ".svg"):
        out_path = out_stem.with_suffix(suffix)
        fig.savefig(out_path, bbox_inches="tight")
        print(f"\nWrote chart to {out_path}")


# Within each library's group, the NeuroMechFly bar sits directly above the
# G1 bar with no gap between them (BAR_HEIGHT must equal 2*BAR_OFFSET for
# their touching edges to land exactly on the group's integer y-position),
# leaving a visible gap only between groups.
BAR_OFFSET = 0.20
BAR_HEIGHT = 0.40


def draw_body_bars(
    ax,
    lib_names,
    y_positions,
    results_by_name,
    key,
    scale,
    unit,
    small_unit,
    color,
    left=0.0,
):
    """Draws one body's bars (one per library in `lib_names`, at the matching
    `y_positions`) on `ax`, skipping libraries with no value for `key`, and
    annotates each with its value (see `format_value`) just past its tip -
    plain "xxx unit", no parens. Bars start at `left` (the axis' lower limit
    on a log-x chart, where 0 isn't drawable) and end at their value.

    Every FlexIK bar is drawn at FLEXIK_ALPHA with its value label bold;
    every other library's bar gets OTHER_ALPHA and a plain-weight label.

    Returns the widest x-extent actually drawn (unpadded, so the caller
    decides how much room to leave past it), or 0.0 if no library had data.
    """
    present = [
        (y, lib, results_by_name[lib][key] * scale)
        for y, lib in zip(y_positions, lib_names, strict=True)
        if lib in results_by_name and results_by_name[lib].get(key) is not None
    ]
    if not present:
        return 0.0

    ys = [y for y, _, _ in present]
    values = [v for _, _, v in present]

    widths = [v - left for v in values]
    bars = ax.barh(ys, widths, left=left, height=BAR_HEIGHT, color=color, zorder=3)
    for bar, (_, lib, value) in zip(bars, present, strict=True):
        is_flexik = lib.startswith("flexik-")
        bar.set_alpha(FLEXIK_ALPHA if is_flexik else OTHER_ALPHA)
        weight = "bold" if is_flexik else "normal"
        ax.annotate(
            format_value(value, unit, small_unit),
            (value, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            fontsize=TEXT_NUMBER_FONTSIZE,
            fontweight=weight,
            textcoords="offset points",
            ha="left",
            va="center",
            zorder=4,
        )
    return max(values)


def plot_chart(results_by_body, log_x=False):
    """Writes `comparison.{pdf,svg}`, or with `log_x`, `comparison-logx.{pdf,svg}`
    (log x axis, half-width panels)."""
    try:
        import matplotlib

        # Only ever saves to a file, so no display is needed.
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        print(
            "\n(matplotlib not installed - skipping chart; the table above is still complete)"
        )
        return

    nmf_by_name = {r["name"]: r for r in results_by_body.get("neuromechfly", [])}
    g1_by_name = {r["name"]: r for r in results_by_body.get("g1", [])}
    # ORDER, filtered to libraries actually present in either body; reversed
    # for barh so it reads top-to-bottom in ORDER (fastest-per-library
    # first).
    lib_names = [n for n in ORDER if n in nmf_by_name or n in g1_by_name]
    if not lib_names:
        print("\n(no whole-tree results found - skipping chart)")
        return
    ordered_libs = list(reversed(lib_names))
    display_names = [DISPLAY_NAMES.get(n, n) for n in ordered_libs]
    group_ys = list(range(len(ordered_libs)))

    setup_style()

    panel_width = PANEL_WIDTH / 2 if log_x else PANEL_WIDTH
    fig_width = LEFT_MARGIN + panel_width + RIGHT_MARGIN
    fig, axes = plt.subplots(4, 1, figsize=(fig_width, 17))
    # Manually tuned for this 4x1 layout: top=0.94 leaves room for the
    # legend (no suptitle); hspace=0.4 keeps panel titles/labels from
    # overlapping their neighbors; LEFT_MARGIN fits the longest library label
    # ("Pinocchio (Python)").
    fig.subplots_adjust(
        hspace=0.4,
        left=LEFT_MARGIN / fig_width,
        right=1 - RIGHT_MARGIN / fig_width,
        top=0.94,
        bottom=0.045,
    )

    # FlexIK's 3 language variants (6 bars: NeuroMechFly + G1 each) sit last
    # in ordered_libs (ORDER's first 3, after the top-to-bottom reversal),
    # i.e. the topmost groups in every panel.
    flexik_count = sum(1 for n in ordered_libs if n.startswith("flexik-"))

    for metric in METRICS:
        ax = axes[metric["row"]]
        key, title, xlabel, unit, small_unit, scale = (
            metric["key"],
            metric["title"],
            metric["xlabel"],
            metric["unit"],
            metric["small_unit"],
            metric["scale"],
        )

        values = [
            r[key] * scale
            for by_name in (nmf_by_name, g1_by_name)
            for r in by_name.values()
            if r.get(key) is not None
        ]
        # On a log axis, bars start at the decade below the smallest value.
        left = 10 ** math.floor(math.log10(min(values))) if log_x and values else 0.0

        nmf_ys = [y + BAR_OFFSET for y in group_ys]
        g1_ys = [y - BAR_OFFSET for y in group_ys]
        widest_nmf = draw_body_bars(
            ax,
            ordered_libs,
            nmf_ys,
            nmf_by_name,
            key,
            scale,
            unit,
            small_unit,
            NEUROMECHFLY_COLOR,
            left,
        )
        widest_g1 = draw_body_bars(
            ax,
            ordered_libs,
            g1_ys,
            g1_by_name,
            key,
            scale,
            unit,
            small_unit,
            G1_COLOR,
            left,
        )
        widest = max(widest_nmf, widest_g1)
        if widest == 0.0:
            ax.set_title(f"{title}\n(no data)")
            continue

        if flexik_count:
            ax.axhspan(
                len(ordered_libs) - flexik_count - 0.5,
                len(ordered_libs) - 1 + 0.5,
                color=HIGHLIGHT_COLOR,
                alpha=HIGHLIGHT_ALPHA,
                zorder=0,
            )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_yticks(group_ys, labels=display_names, va="center")
        # FlexIK's groups sit last in ordered_libs (see flexik_count
        # above); bold their labels the same way their bar values are bold.
        for label in ax.get_yticklabels()[len(ordered_libs) - flexik_count :]:
            label.set_fontweight("bold")
        ax.set_ylim(-0.5, len(ordered_libs) - 1 + 0.5)
        despine(ax)
        if log_x:
            ax.set_xscale("log")
            ax.set_xlim(left, widest * LOG_XLIM_PAD)
        else:
            ax.set_xlim(0, widest * XLIM_PAD)

    legend_handles = [
        Patch(facecolor=NEUROMECHFLY_COLOR, label=LEGEND_LABELS["neuromechfly"]),
        Patch(facecolor=G1_COLOR, label=LEGEND_LABELS["g1"]),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    out_name = "comparison-logx" if log_x else "comparison"
    save_chart(fig, RESULTS_DIR / out_name)


if __name__ == "__main__":
    results, excluded = load_results()
    results_by_body = group_by_body(results)
    excluded_by_body = group_by_body(excluded)
    for body, body_results in results_by_body.items():
        print(f"\n=== {BODY_TITLES.get(body, body)} ===")
        print_table(body_results, excluded_by_body.get(body, []))
    plot_chart(results_by_body)
    plot_chart(results_by_body, log_x=True)
