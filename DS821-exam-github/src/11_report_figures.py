"""
Step 11: The four figures in the report, drawn from the saved results.

This step trains and scores nothing. It reads the result tables that steps 08b,
08c, 08d, 09, 09d and 10 wrote to outputs/ and draws Figures 1, 2, D1 and D2 of
the report, so every figure can be traced to the numbers behind it.

Figure 1   Macro-F1 on my 300 test labels against batch inference time per
           million headlines (09_test_results.csv, 09_speed_cost.csv,
           09d_bigger_teacher.csv).
Figure 2   DistilBERT over three seeds: macro-F1 and negative-class recall on
           my test labels, for 4,500 and 9,488 labels from the 7B teacher and
           4,500 labels from the 14B teacher (08c_seeds.csv,
           08d_student_from_14b.csv).
Figure D1  Learning curves of the four students against the teacher's labels
           on the 499 validation headlines (08b_learning_curve.csv).
Figure D2  Mean abnormal return around the news by DistilBERT sentiment,
           2009-2020, with approximate 95 % intervals (10_event_study.csv).

Input:  the CSV files above, in outputs/
Output: outputs/figure_1_cost_quality.png, figure_2_seeds.png,
        figure_D1_learning_curves.png, figure_D2_event_study.png,
        11_report_figures_log.json

Run:  python src/11_report_figures.py            (CPU, a few seconds)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from text_utils import write_log  # noqa: E402

OUT = config.OUTPUT_DIR

# One palette for all four figures (colour-blind safe).
BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#7A5AA6"
GREY, GRID, INK = "#6C757D", "#DCE1E7", "#212529"
DPI = 340

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 12, "axes.edgecolor": "#4A5056",
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})


def read(name):
    """Read one result table from outputs/."""
    return pd.read_csv(OUT / name)


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Written: {path}")
    return path


def figure_1():
    """Quality against cost: one point per model."""
    scores = read("09_test_results.csv").set_index("model")["macro_f1"]
    speed = read("09_speed_cost.csv").set_index("model")
    big = read("09d_bigger_teacher.csv").set_index("model")

    # (key, label, hours per million, macro-F1, kind, label offset in points, alignment)
    points = [
        ("nb", "Naive Bayes", speed.loc["nb", "hours_per_million"], scores["nb"], "cpu", (10, -22), "left"),
        ("tfidf_lr", "TF-IDF + LR", speed.loc["tfidf_lr", "hours_per_million"], scores["tfidf_lr"], "cpu", (12, 14), "left"),
        ("emb_lr", "Embeddings + LR", speed.loc["emb_lr", "hours_per_million"], scores["emb_lr"], "gpu", (-12, 16), "right"),
        ("zero_shot", "Zero-shot embeddings", speed.loc["zero_shot", "hours_per_million"], scores["zero_shot"], "gpu", (12, 0), "left"),
        ("distilbert", "DistilBERT (7B labels)", speed.loc["distilbert", "hours_per_million"], scores["distilbert"], "gpu", (12, 14), "left"),
        ("finbert", "FinBERT (off the shelf)", speed.loc["finbert", "hours_per_million"], scores["finbert"], "gpu", (12, -14), "left"),
        ("teacher", "Qwen2.5-7B", speed.loc["teacher", "hours_per_million"], scores["teacher"], "teacher", (-12, -20), "right"),
        ("teacher_14b", "Qwen2.5-14B", big.loc["teacher_14b", "gpu_hours_per_million"], big.loc["teacher_14b", "macro_f1"],
         "teacher", (-12, 22), "right"),
    ]
    style = {"cpu": dict(marker="s", color=BLUE, s=70),
             "gpu": dict(marker="o", color=BLUE, s=70),
             "teacher": dict(marker="D", color=ORANGE, s=70)}

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for _, label, x, y, kind, offset, ha in points:
        ax.scatter(x, y, zorder=3, **style[kind])
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    ha=ha, va="center", fontsize=11, color=INK)
    ax.set_xscale("log")
    ticks = [0.003, 0.01, 0.1, 1, 10, 100, 1000]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.3f}".rstrip("0").rstrip(".") if v < 1 else f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.0025, 1100)
    ax.set_ylim(0.33, 0.935)
    ax.grid(True, color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.set_xlabel("Batch inference time per million headlines (hours; log scale)")
    ax.set_ylabel("Macro-F1 on human-labelled test set")
    handles = [Line2D([], [], linestyle="", marker="s", color=BLUE, markersize=9, label="CPU model"),
               Line2D([], [], linestyle="", marker="o", color=BLUE, markersize=9, label="GPU model"),
               Line2D([], [], linestyle="", marker="D", color=ORANGE, markersize=9, label="GPU teacher")]
    ax.legend(handles=handles, loc="lower right")
    return save(fig, "figure_1_cost_quality.png")


def figure_d1():
    """Learning curves against the teacher's labels on the validation set."""
    curve = read("08b_learning_curve.csv")
    lines = [("nb", "Naive Bayes", BLUE, "o"), ("tfidf_lr", "TF-IDF + LR", ORANGE, "s"),
             ("emb_lr", "Embeddings + LR", GREEN, "^"), ("distilbert", "DistilBERT", PURPLE, "D")]

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for key, label, colour, marker in lines:
        d = curve[curve["student"] == key].sort_values("n_train")
        ax.plot(d["n_train"], d["macro_f1"], color=colour, marker=marker, linewidth=2.6,
                markersize=8, label=label, zorder=3)
    ax.axvline(4500, color=GREY, linestyle="--", linewidth=1.8, zorder=2)
    ax.text(4500 * 0.95, 0.905, "Initial training set\n(4,500 labels)", ha="right", va="top",
            color=GREY, fontsize=10.5)
    sizes = sorted(curve["n_train"].unique())
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlim(sizes[0] * 0.9, sizes[-1] * 1.08)
    ax.set_ylim(0.36, 0.92)
    ax.grid(True, axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.set_xlabel("Number of 7B teacher-labelled training headlines (log scale)")
    ax.set_ylabel("Validation macro-F1 against teacher labels")
    ax.legend(loc="upper left")
    return save(fig, "figure_D1_learning_curves.png")


def figure_2():
    """Three seeds per setting: macro-F1 and negative-class recall."""
    seeds = read("08c_seeds.csv")
    from_14b = read("08d_student_from_14b.csv")
    settings = [
        ("7B · 4,500 labels", seeds[seeds["n_train"] == 4500]),
        ("7B · 9,488 labels", seeds[seeds["n_train"] == 9488]),
        ("14B · 4,500 labels", from_14b[from_14b["teacher"] == "14b"]),
    ]
    panels = [("test_macro_f1", "Macro-F1", (0.70, 0.825), [0.70, 0.73, 0.76, 0.79, 0.82], lambda v: f"{v:.3f}",
               lambda v, _: f"{v:.2f}"),
              ("test_negative_recall", "Negative recall", (0.64, 0.93), [0.65, 0.70, 0.75, 0.80, 0.85, 0.90],
               lambda v: f"{100 * v:.1f}%", lambda v, _: f"{100 * v:.0f}%")]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    for ax, (col, title, xlim, ticks, mean_fmt, tick_fmt) in zip(axes, panels):
        for i, (_, d) in enumerate(settings):
            y = len(settings) - 1 - i
            values = d[col].astype(float)
            ax.plot([values.min(), values.max()], [y + 0.12, y + 0.12], color="#9AA5AE", linewidth=3, zorder=2)
            ax.scatter(values, [y + 0.12] * len(values), color=BLUE, s=75, edgecolor="white",
                       linewidth=1.2, zorder=3)
            mean = values.mean()
            ax.scatter(mean, y - 0.14, marker="D", color=ORANGE, s=70, zorder=3)
            ax.annotate(mean_fmt(mean), (mean, y - 0.14), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=11, color=INK)
        ax.set_title(title, fontsize=13, color=INK)
        ax.set_xlim(*xlim)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(tick_fmt))
        ax.grid(True, axis="x", color=GRID, linewidth=0.9)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(settings)))
    axes[0].set_yticklabels([s[0] for s in reversed(settings)], fontsize=12)
    axes[0].set_ylim(-0.6, len(settings) - 0.45)
    handles = [Line2D([], [], linestyle="", marker="o", color=BLUE, markersize=9, label="Individual seed"),
               Line2D([], [], linestyle="", marker="D", color=ORANGE, markersize=9, label="Mean"),
               Line2D([], [], color="#9AA5AE", linewidth=3, label="Observed seed range")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, "figure_2_seeds.png")


def figure_d2():
    """Event study: mean abnormal return by sentiment group, 95 % intervals."""
    ev = read("10_event_study.csv")
    groups = [("positive", "Positive sentiment", BLUE, "o", -0.045),
              ("neutral", "Neutral sentiment", GREY, "s", 0.0),
              ("negative", "Negative sentiment", ORANGE, "^", 0.045)]

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.axhline(0, color=GREY, linewidth=1.4, zorder=1)
    ax.axvline(0, color="#AEB5BC", linestyle="--", linewidth=1.3, zorder=1)
    for key, label, colour, marker, shift in groups:
        d = ev[ev["group"] == key].sort_values("day")
        ax.errorbar(d["day"] + shift, d["mean_ar_bp"], yerr=1.96 * d["se_bp"], color=colour, marker=marker,
                    markersize=8, linewidth=2.6, capsize=4, elinewidth=1.8, label=label, zorder=3)
    ax.set_xticks([-1, 0, 1, 2])
    ax.set_xticklabels(["\u22121", "0", "+1", "+2"])
    ax.grid(True, axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.set_xlabel("Trading days relative to the news date")
    ax.set_ylabel("Mean market-adjusted return (basis points)")
    ax.legend(loc="upper right")
    return save(fig, "figure_D2_event_study.png")


def main():
    written = [figure_1(), figure_2(), figure_d1(), figure_d2()]
    write_log(OUT / "11_report_figures_log.json",
              {"figures": [p.name for p in written],
               "sources": ["08b_learning_curve.csv", "08c_seeds.csv", "08d_student_from_14b.csv",
                           "09_test_results.csv", "09_speed_cost.csv", "09d_bigger_teacher.csv",
                           "10_event_study.csv"]})


if __name__ == "__main__":
    main()
