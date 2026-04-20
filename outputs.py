from __future__ import annotations

import json
from typing import Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats as scipy_stats

try:
    from .config import COMMON_DOMAINS, Paths
    from .models import TestResult
except ImportError:
    from config import COMMON_DOMAINS, Paths
    from models import TestResult


# Colors and stylying

PALETTE = {
    "blue":   "#2A6EBB",
    "orange": "#E07B39",
    "green":  "#3BAA6E",
    "red":    "#C0392B",
    "purple": "#7B5EA7",
    "teal":   "#1A8D9E",
    "gold":   "#D4A017",
    "slate":  "#5C6B73",
}

sns.set_theme(
    style="whitegrid",
    font="DejaVu Sans",
    rc={
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 140,
    },
)


def _add_sig_stars(ax, x1: float, x2: float, y: float, p: float, h: float = 0.02) -> None:
    """Draw a bracket + significance stars between two x positions."""
    stars = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.2, c="black")
    ax.text((x1 + x2) / 2, y + h + 0.005, stars, ha="center", va="bottom", fontsize=10)


def _annotate_r(ax, r: float, p: float, loc: str = "lower right") -> None:
    """Add a Pearson r and p annotation to a scatter/reg plot."""
    p_str = f"p < .001" if p < 0.001 else f"p = {p:.3f}"
    text = f"r = {r:.2f}\n{p_str}"
    props = dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.8)
    locs = {
        "lower right": (0.97, 0.05),
        "upper left": (0.03, 0.95),
        "lower left": (0.03, 0.05),
    }
    xy = locs.get(loc, (0.97, 0.05))
    ax.annotate(text, xy=xy, xycoords="axes fraction", ha="right" if "right" in loc else "left",
                va="bottom" if "lower" in loc else "top", fontsize=8.5, bbox=props)

# I/O helpers

def ensure_dirs(paths: Paths) -> None:
    for path in [paths.output_dir, paths.figures_dir, paths.tables_dir]:
        path.mkdir(parents=True, exist_ok=True)


def save_tables(
    paths: Paths,
    included: pd.DataFrame,
    trials_inc: pd.DataFrame,
    words_inc: pd.DataFrame,
    pairs_inc: pd.DataFrame,
    participant_summary: pd.DataFrame,
    test_results: list[TestResult],
) -> None:
    included.to_csv(paths.tables_dir / "participants_included.csv", index=False)
    trials_inc.to_csv(paths.tables_dir / "trial_level_metrics.csv", index=False)
    words_inc.to_csv(paths.tables_dir / "word_level_metrics.csv", index=False)
    pairs_inc.to_csv(paths.tables_dir / "pair_level_metrics.csv", index=False)
    participant_summary.to_csv(paths.tables_dir / "participant_summary.csv", index=False)
    pd.DataFrame([vars(x) for x in test_results]).to_csv(
        paths.tables_dir / "hypothesis_tests.csv", index=False
    )


def save_summary_json(
    paths: Paths,
    raw_count: int,
    included: pd.DataFrame,
    trials_inc: pd.DataFrame,
    participant_summary: pd.DataFrame,
    test_results: list[TestResult],
) -> None:
    summary = {
        "n_raw_participants": int(raw_count),
        "n_included": int(included.shape[0]),
        "n_trial_rows": int(trials_inc.shape[0]),
        "mean_total_words": float(participant_summary["total_words"].mean()),
        "sd_total_words": float(participant_summary["total_words"].std(ddof=1)),
        "mean_transition_irt_ms": float(participant_summary["mean_transition_irt_ms"].mean()),
        "sd_transition_irt_ms": float(participant_summary["mean_transition_irt_ms"].std(ddof=1)),
        "top_hypothesis": min(
            test_results,
            key=lambda x: x.adjusted_p if x.adjusted_p is not None else 1.0,
        ).code,
    }
    paths.summary_json.write_text(json.dumps(summary, indent=2))

# Figure 1 – Rich descriptive dashboard (3-panel)

def plot_descriptive_dashboard(paths: Paths, participant_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Participant-Level Descriptive Statistics", fontsize=14, fontweight="bold", y=1.01)

    # Panel A: total words distribution with KDE and mean line
    ax = axes[0]
    col = "total_words"
    data = participant_summary[col].dropna()
    sns.histplot(data, kde=True, ax=ax, color=PALETTE["blue"], alpha=0.75, edgecolor="white", linewidth=0.5)
    ax.axvline(data.mean(), color=PALETTE["red"], linestyle="--", linewidth=1.5, label=f"Mean = {data.mean():.1f}")
    ax.set_title("A  Total Words per Participant", loc="left", fontweight="bold")
    ax.set_xlabel("Total words across main domains")
    ax.set_ylabel("Count")
    ax.legend(frameon=False, fontsize=8.5)

    # Panel B: Mean transition IRT — raincloud (box + strip + KDE)
    ax = axes[1]
    irt = participant_summary["mean_transition_irt_ms"].dropna()
    sns.violinplot(y=irt, ax=ax, color=PALETTE["teal"], inner=None, linewidth=0, alpha=0.55, cut=0)
    sns.boxplot(
        y=irt, ax=ax,
        width=0.15,
        boxprops=dict(facecolor="white", edgecolor=PALETTE["teal"], linewidth=1.5),
        medianprops=dict(color=PALETTE["red"], linewidth=2),
        whiskerprops=dict(color=PALETTE["teal"]),
        capprops=dict(color=PALETTE["teal"]),
        flierprops=dict(marker="o", markersize=3, alpha=0.5),
    )
    sns.stripplot(y=irt, ax=ax, color=PALETTE["slate"], alpha=0.6, size=4, jitter=0.08)
    ax.set_title("B  Mean Transition IRT", loc="left", fontweight="bold")
    ax.set_ylabel("Milliseconds")
    ax.set_xlabel("")

    # Panel C: Neighborhood distance — violin + swarm
    ax = axes[2]
    nd = participant_summary["mean_knn_distance"].dropna()
    sns.violinplot(y=nd, ax=ax, color=PALETTE["gold"], inner=None, linewidth=0, alpha=0.55, cut=0)
    sns.boxplot(
        y=nd, ax=ax,
        width=0.15,
        boxprops=dict(facecolor="white", edgecolor=PALETTE["gold"], linewidth=1.5),
        medianprops=dict(color=PALETTE["red"], linewidth=2),
        whiskerprops=dict(color=PALETTE["gold"]),
        capprops=dict(color=PALETTE["gold"]),
        flierprops=dict(marker="o", markersize=3, alpha=0.5),
    )
    sns.stripplot(y=nd, ax=ax, color=PALETTE["slate"], alpha=0.6, size=4, jitter=0.08)
    ax.set_title("C  Mean Neighborhood Distance", loc="left", fontweight="bold")
    ax.set_ylabel("Normalized SpAM distance")
    ax.set_xlabel("")

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_1_descriptives.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 2 – Animals vs Foods paired comparison

def plot_domain_comparison(paths: Paths, trials_inc: pd.DataFrame) -> None:
    common = trials_inc.loc[trials_inc["domain"].isin(COMMON_DOMAINS)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Animals vs. Foods Domain Comparison", fontsize=14, fontweight="bold", y=1.01)

    # Panel A: words produced
    ax = axes[0]
    pal = {"animals": PALETTE["blue"], "foods": PALETTE["orange"]}
    sns.boxplot(data=common, x="domain", y="n_words", hue="domain", ax=ax, palette=pal,
                legend=False, width=0.45,
                boxprops=dict(linewidth=1.5),
                medianprops=dict(color=PALETTE["red"], linewidth=2))
    sns.stripplot(data=common, x="domain", y="n_words", ax=ax,
                  color="black", alpha=0.55, jitter=0.12, size=4)
    # paired lines
    pivot = common.pivot(index="subject_id", columns="domain", values="n_words").dropna()
    for _, row in pivot.iterrows():
        ax.plot([0, 1], [row["animals"], row["foods"]], color="grey", alpha=0.25, lw=0.8)
    ax.set_title("A  Words Produced", loc="left", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Words in 60 seconds")
    ax.set_xticklabels(["Animals", "Foods"])

    # Panel B: mean knn distance
    ax = axes[1]
    sns.boxplot(data=common, x="domain", y="mean_knn_distance", hue="domain", ax=ax,
                palette=pal, legend=False, width=0.45,
                boxprops=dict(linewidth=1.5),
                medianprops=dict(color=PALETTE["red"], linewidth=2))
    sns.stripplot(data=common, x="domain", y="mean_knn_distance", ax=ax,
                  color="black", alpha=0.55, jitter=0.12, size=4)
    pivot_knn = common.pivot(index="subject_id", columns="domain", values="mean_knn_distance").dropna()
    for _, row in pivot_knn.iterrows():
        ax.plot([0, 1], [row["animals"], row["foods"]], color="grey", alpha=0.25, lw=0.8)
    ax.set_title("B  Mean Neighborhood Distance", loc="left", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Normalized SpAM distance")
    ax.set_xticklabels(["Animals", "Foods"])

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_2_domain_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 3 – Observed vs null consecutive distance (H1)

def plot_observed_vs_null(paths: Paths, participant_summary: pd.DataFrame) -> None:
    diffs = participant_summary["observed_minus_null_consecutive_distance"].dropna()
    t_stat, p_val = scipy_stats.ttest_1samp(diffs, popmean=0, alternative="less")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("H1 — Consecutive Responses Are Spatially Closer Than Chance", fontsize=13, fontweight="bold")

    # Panel A: histogram of differences
    ax = axes[0]
    sns.histplot(diffs, kde=True, ax=ax, color=PALETTE["green"], alpha=0.75, edgecolor="white")
    ax.axvline(0, color="black", linestyle="--", linewidth=1.2, label="Null (chance)")
    ax.axvline(diffs.mean(), color=PALETTE["red"], linestyle="-", linewidth=1.5,
               label=f"Observed mean = {diffs.mean():.3f}")
    ax.fill_betweenx([0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 10],
                     diffs.min() - 0.01, 0, alpha=0.08, color=PALETTE["green"])
    ax.set_title("A  Distribution of Observed − Null Distances", loc="left", fontweight="bold")
    ax.set_xlabel("Observed minus permuted mean distance\n(negative = tighter-than-chance)")
    ax.set_ylabel("Count")
    ax.legend(frameon=False, fontsize=8.5)
    p_str = "p < .001" if p_val < 0.001 else f"p = {p_val:.3f}"
    ax.annotate(f"t = {t_stat:.2f}, {p_str}", xy=(0.03, 0.93), xycoords="axes fraction",
                fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.8))

    # Panel B: one-sample strip + CI
    ax = axes[1]
    se = scipy_stats.sem(diffs)
    ci = scipy_stats.t.ppf(0.975, df=len(diffs) - 1) * se
    ax.errorbar(0, diffs.mean(), yerr=ci, fmt="o", color=PALETTE["red"], ms=10,
                capsize=6, capthick=1.8, lw=2, label="Mean ± 95% CI")
    sns.stripplot(y=diffs, ax=ax, color=PALETTE["slate"], alpha=0.55, size=5, jitter=0.15, x=np.zeros(len(diffs)))
    ax.axhline(0, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("B  Participant-Level Differences", loc="left", fontweight="bold")
    ax.set_ylabel("Observed − Null distance")
    ax.set_xlabel("")
    ax.set_xticks([])
    ax.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_3_observed_vs_null.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 4 – Within- vs between-cluster IRTs (H2) — paired + effect size

def plot_within_between_irt(paths: Paths, trials_inc: pd.DataFrame) -> None:
    subset = trials_inc[["subject_id", "mean_within_cluster_irt_ms", "mean_between_cluster_irt_ms"]].dropna()
    by_subj = (
        subset.groupby("subject_id")
        .agg(
            within=("mean_within_cluster_irt_ms", "mean"),
            between=("mean_between_cluster_irt_ms", "mean"),
        )
        .reset_index()
    )
    long = by_subj.melt(id_vars="subject_id", var_name="type", value_name="irt_ms")
    mapping = {"within": "Within cluster", "between": "Between clusters"}
    long["type"] = long["type"].map(mapping)
    diffs = by_subj["within"].values - by_subj["between"].values
    t_stat, p_val = scipy_stats.ttest_rel(by_subj["within"], by_subj["between"], alternative="less")
    cohen_d = np.mean(diffs) / np.std(diffs, ddof=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("H2 — Within- vs Between-Cluster Transition IRTs", fontsize=13, fontweight="bold")

    # Panel A: paired comparison
    ax = axes[0]
    pal2 = {"Within cluster": PALETTE["blue"], "Between clusters": PALETTE["red"]}
    sns.boxplot(data=long, x="type", y="irt_ms", hue="type", ax=ax,
                palette=pal2, legend=False, width=0.42,
                medianprops=dict(color="black", linewidth=2))
    sns.stripplot(data=long, x="type", y="irt_ms", ax=ax, color="grey", alpha=0.45, jitter=0.1, size=3.5)
    for _, row in by_subj.iterrows():
        ax.plot([0, 1], [row["within"], row["between"]], color="grey", alpha=0.3, lw=0.8)
    ymax = long["irt_ms"].max() * 1.08
    _add_sig_stars(ax, 0, 1, ymax * 0.95, p_val, h=ymax * 0.04)
    ax.set_title("A  Paired Comparison", loc="left", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Mean IRT (ms)")

    # Panel B: distribution of within-minus-between differences
    ax = axes[1]
    sns.histplot(diffs, kde=True, ax=ax, color=PALETTE["purple"], alpha=0.75, edgecolor="white")
    ax.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax.axvline(np.mean(diffs), color=PALETTE["red"], linewidth=1.8,
               label=f"Mean = {np.mean(diffs):.0f} ms")
    ax.set_title("B  Within − Between Difference per Participant", loc="left", fontweight="bold")
    ax.set_xlabel("IRT difference (ms) — negative = within faster")
    ax.set_ylabel("Count")
    p_str = "p < .001" if p_val < 0.001 else f"p = {p_val:.3f}"
    ax.annotate(f"t = {t_stat:.2f}, {p_str}\nd = {cohen_d:.2f}",
                xy=(0.97, 0.93), xycoords="axes fraction", ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.8))
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_4_within_between_irt.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 5 – Transition distance → IRT slope distribution (H3)

def plot_distance_irt_slopes(paths: Paths, participant_summary: pd.DataFrame, pairs_inc: pd.DataFrame) -> None:
    slopes = participant_summary["transition_distance_irt_slope"].dropna()
    t_stat, p_val = scipy_stats.ttest_1samp(slopes, popmean=0, alternative="greater")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("H3 — Transition Distance Predicts Retrieval Latency", fontsize=13, fontweight="bold")

    # Panel A: distribution of participant slopes
    ax = axes[0]
    sns.histplot(slopes, kde=True, ax=ax, color=PALETTE["teal"], alpha=0.75, edgecolor="white")
    ax.axvline(0, color="black", linestyle="--", linewidth=1.2, label="Null slope = 0")
    ax.axvline(slopes.mean(), color=PALETTE["red"], linewidth=1.8, label=f"Mean slope = {slopes.mean():.2f}")
    ax.set_title("A  Distribution of Participant-Level Slopes", loc="left", fontweight="bold")
    ax.set_xlabel("Slope: log(IRT) ~ consecutive SpAM distance")
    ax.set_ylabel("Count")
    ax.legend(frameon=False, fontsize=8.5)
    p_str = "p < .001" if p_val < 0.001 else f"p = {p_val:.3f}"
    ax.annotate(f"t = {t_stat:.2f}, {p_str}", xy=(0.97, 0.93), xycoords="axes fraction",
                ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="grey", alpha=0.8))

    # Panel B: pooled scatter of distance vs IRT with LOWESS
    ax = axes[1]
    sample = pairs_inc[["distance", "irt_ms"]].dropna().sample(
        min(600, len(pairs_inc)), random_state=42
    )
    ax.scatter(sample["distance"], np.log(sample["irt_ms"] + 1),
               alpha=0.25, s=18, color=PALETTE["teal"], edgecolors="none")
    # LOWESS trend
    from scipy.interpolate import make_interp_spline
    xs = np.array(sorted(sample["distance"]))
    _x, _y = xs, np.log(sample.sort_values("distance")["irt_ms"] + 1)
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        smoothed = lowess(_y, _x, frac=0.4)
        ax.plot(smoothed[:, 0], smoothed[:, 1], color=PALETTE["red"], lw=2, label="LOWESS")
        ax.legend(frameon=False, fontsize=8.5)
    except Exception:
        pass
    ax.set_title("B  Pooled Distance vs log(IRT)", loc="left", fontweight="bold")
    ax.set_xlabel("Consecutive SpAM distance")
    ax.set_ylabel("log(IRT + 1) ms")

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_5_distance_irt_slopes.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 6 – Temporal position effects (H4, H5)

def plot_position_effects(paths: Paths, pairs_inc: pd.DataFrame) -> None:
    binned = pairs_inc.copy()
    binned["position_bin"] = pd.cut(binned["transition_prop"], bins=np.linspace(0, 1, 6), include_lowest=True)
    summary = (
        binned.groupby("position_bin", observed=True)
        .agg(
            mean_irt=("irt_ms", "mean"),
            se_irt=("irt_ms", scipy_stats.sem),
            mean_distance=("distance", "mean"),
            se_distance=("distance", scipy_stats.sem),
            switch_rate=("within_cluster", lambda x: 1 - x.mean()),
        )
        .reset_index()
    )
    x = np.arange(len(summary))
    labels = [f"Q{i+1}" for i in range(len(summary))]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("H4 & H5 — Retrieval Slows and Spreads Out Over Serial Position",
                 fontsize=13, fontweight="bold")

    # Panel A: IRT + distance dual axis
    ax1 = axes[0]
    ax2 = ax1.twinx()
    ax1.errorbar(x, summary["mean_irt"], yerr=summary["se_irt"] * 1.96,
                 marker="o", color=PALETTE["blue"], lw=2, capsize=4, label="Mean IRT (ms)")
    ax2.errorbar(x, summary["mean_distance"], yerr=summary["se_distance"] * 1.96,
                 marker="s", color=PALETTE["orange"], lw=2, capsize=4, linestyle="--", label="Mean distance")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Transition quintile (1 = early, 5 = late)")
    ax1.set_ylabel("Mean IRT (ms)", color=PALETTE["blue"])
    ax2.set_ylabel("Mean consecutive distance", color=PALETTE["orange"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["blue"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["orange"])
    ax1.set_title("A  IRT and Distance by Position", loc="left", fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.5, loc="upper left")

    # Panel B: switch rate over position
    ax = axes[1]
    ax.bar(x, summary["switch_rate"], color=PALETTE["purple"], alpha=0.75, edgecolor="white")
    ax.plot(x, summary["switch_rate"], marker="D", color=PALETTE["red"], lw=1.5, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Transition quintile (1 = early, 5 = late)")
    ax.set_ylabel("Cluster switch rate")
    ax.set_title("B  Cluster Switch Rate Over Time", loc="left", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_6_position_effects.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 7 – Fluency output relationships (H7, H8)

def plot_fluency_relationships(paths: Paths, participant_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Lexical Organisation Predicts Verbal Fluency Output", fontsize=13, fontweight="bold")

    for ax, xcol, xlabel, color, loc, title in [
        (axes[0], "mean_knn_distance", "Mean neighborhood distance", PALETTE["teal"],
         "upper right", "A  H7: Tighter Neighborhoods → More Words"),
        (axes[1], "mean_transition_irt_ms", "Mean transition IRT (ms)", PALETTE["purple"],
         "upper right", "B  H8: Shorter IRTs → More Words"),
    ]:
        sub = participant_summary[[xcol, "total_words"]].dropna()
        r, p = scipy_stats.pearsonr(sub[xcol], sub["total_words"])
        sns.regplot(data=sub, x=xcol, y="total_words", ax=ax,
                    scatter_kws={"s": 50, "alpha": 0.65, "color": color, "edgecolors": "white", "linewidths": 0.5},
                    line_kws={"color": PALETTE["red"], "lw": 2},
                    ci=95)
        _annotate_r(ax, r, p, loc="lower left" if "knn" in xcol else "lower right")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Total words produced")

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_7_fluency_relationships.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 8 – Self-rated Hindi fluency vs behavioural measures (H9, H10)

def plot_fluency_score_relationships(paths: Paths, participant_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Self-Rated Hindi Fluency vs Behavioural Measures (H9, H10)",
                 fontsize=13, fontweight="bold")

    for ax, ycol, ylabel, color, title in [
        (axes[0], "total_words", "Total words produced", PALETTE["green"],
         "A  H9: Fluency Score → Total Output"),
        (axes[1], "mean_transition_irt_ms", "Mean transition IRT (ms)", PALETTE["orange"],
         "B  H10: Fluency Score → Retrieval Speed"),
    ]:
        sub = participant_summary[["fluency_score", ycol]].dropna()
        r, p = scipy_stats.pearsonr(sub["fluency_score"], sub[ycol])
        sns.regplot(data=sub, x="fluency_score", y=ycol, ax=ax,
                    scatter_kws={"s": 50, "alpha": 0.65, "color": color, "edgecolors": "white"},
                    line_kws={"color": PALETTE["red"], "lw": 2, "linestyle": "--"},
                    ci=95)
        _annotate_r(ax, r, p, loc="lower right")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Hindi fluency composite (Hi_Read + Hi_Write + Confidence)")
        ax.set_ylabel(ylabel)

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_8_fluency_score_vs_behaviour.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 9 – SpAM spatial layout heatmap (aggregate)

def plot_spam_heatmap(paths: Paths, words_inc: pd.DataFrame) -> None:
    if words_inc.empty or "x_norm" not in words_inc.columns:
        return

    domains = [d for d in COMMON_DOMAINS if d in words_inc["domain"].unique()]
    if not domains:
        return

    fig, axes = plt.subplots(1, len(domains), figsize=(6 * len(domains), 5))
    if len(domains) == 1:
        axes = [axes]
    fig.suptitle("Aggregate SpAM Word Placement Density", fontsize=13, fontweight="bold")

    for ax, domain in zip(axes, domains):
        sub = words_inc.loc[words_inc["domain"] == domain, ["x_norm", "y_norm"]].dropna()
        h = ax.hist2d(sub["x_norm"], sub["y_norm"], bins=20,
                      cmap="YlOrRd", density=True)
        plt.colorbar(h[3], ax=ax, label="Density")
        ax.set_title(f"{domain.capitalize()}", fontweight="bold")
        ax.set_xlabel("x (normalized)")
        ax.set_ylabel("y (normalized)")
        ax.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_9_spam_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 10 – Hypothesis summary forest plot

def plot_hypothesis_forest(paths: Paths, test_results: list[TestResult]) -> None:
    results = [r for r in test_results if not np.isnan(r.p_value)]
    results_sorted = sorted(results, key=lambda r: r.adjusted_p if r.adjusted_p else 1.0)

    codes = [r.code for r in results_sorted]
    adj_ps = [r.adjusted_p if r.adjusted_p is not None else 1.0 for r in results_sorted]
    log_ps = [-np.log10(max(p, 1e-10)) for p in adj_ps]
    colors = [
        PALETTE["green"] if p < 0.05 else PALETTE["orange"] if p < 0.1 else PALETTE["red"]
        for p in adj_ps
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(codes))
    bars = ax.barh(y_pos, log_ps, color=colors, edgecolor="white", height=0.65)
    ax.axvline(-np.log10(0.05), color="black", linestyle="--", linewidth=1.2, label="p = .05")
    ax.axvline(-np.log10(0.10), color="grey", linestyle=":", linewidth=1.0, label="p = .10")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(codes, fontsize=10)
    ax.set_xlabel("−log₁₀(FDR-adjusted p-value)", fontsize=11)
    ax.set_title("Hypothesis Test Summary — Effect Strength (FDR-corrected)", fontsize=13, fontweight="bold")
    # Add p-value labels
    for bar, p in zip(bars, adj_ps):
        label = "< .001" if p < 0.001 else f"{p:.3f}"
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f"p = {label}", va="center", fontsize=8)
    # Legend
    patches = [
        mpatches.Patch(color=PALETTE["green"], label="Significant (p < .05)"),
        mpatches.Patch(color=PALETTE["orange"], label="Marginal (p < .10)"),
        mpatches.Patch(color=PALETTE["red"], label="Non-significant"),
    ]
    ax.legend(handles=patches, frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_10_hypothesis_forest.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 11 – H13: Switch rate vs total words


def plot_switch_rate_vs_words(paths: Paths, participant_summary: pd.DataFrame) -> None:
    sub = participant_summary[["switch_rate", "total_words"]].dropna()
    r, p = scipy_stats.pearsonr(sub["switch_rate"], sub["total_words"])

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.regplot(data=sub, x="switch_rate", y="total_words", ax=ax,
                scatter_kws={"s": 55, "alpha": 0.7, "color": PALETTE["purple"], "edgecolors": "white"},
                line_kws={"color": PALETTE["red"], "lw": 2},
                ci=95)
    _annotate_r(ax, r, p, loc="lower left")
    ax.set_title("H13 — Higher Cluster-Switch Rate Predicts Fewer Words\n(Foraging Cost Hypothesis)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Cluster switch rate (proportion of between-cluster transitions)")
    ax.set_ylabel("Total words produced")
    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_11_switch_rate_vs_words.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# Figure 12 – H14 & H15: Switch-rate domain × temporal depletion

def plot_new_hypotheses_panel(paths: Paths, trials_inc: pd.DataFrame, participant_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("New Hypotheses: Domain Switch Rates (H14) & Temporal Depletion (H15)",
                 fontsize=13, fontweight="bold")

    # Panel A: H14 – switch rate animals vs foods
    ax = axes[0]
    common = trials_inc.loc[trials_inc["domain"].isin(COMMON_DOMAINS), ["domain", "switch_rate"]].dropna()
    pal = {"animals": PALETTE["blue"], "foods": PALETTE["orange"]}
    sns.boxplot(data=common, x="domain", y="switch_rate", hue="domain", ax=ax,
                palette=pal, legend=False, width=0.45,
                medianprops=dict(color=PALETTE["red"], linewidth=2))
    sns.stripplot(data=common, x="domain", y="switch_rate", ax=ax,
                  color="grey", alpha=0.55, jitter=0.12, size=4)
    pivot = common.pivot_table(index=common.groupby("domain").cumcount(), columns="domain", values="switch_rate").dropna()
    for _, row in pivot.iterrows():
        ax.plot([0, 1], [row.get("animals", np.nan), row.get("foods", np.nan)],
                color="grey", alpha=0.25, lw=0.8)
    ax.set_title("A  H14: Domain-Level Switch Rates", loc="left", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Cluster switch rate")
    ax.set_xticklabels(["Animals", "Foods"])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))

    # Panel B: H15 – first-half vs second-half IRT
    ax = axes[1]
    if "switch_rate_first_half" in trials_inc.columns and "switch_rate_second_half" in trials_inc.columns:
        sh = (
            trials_inc[["subject_id", "switch_rate_first_half", "switch_rate_second_half"]]
            .dropna()
            .groupby("subject_id")
            .mean()
            .reset_index()
        )
        long_sh = sh.melt(id_vars="subject_id", var_name="half", value_name="switch_rate")
        half_map = {"switch_rate_first_half": "First half", "switch_rate_second_half": "Second half"}
        long_sh["half"] = long_sh["half"].map(half_map)
        pal2 = {"First half": PALETTE["teal"], "Second half": PALETTE["gold"]}
        sns.boxplot(data=long_sh, x="half", y="switch_rate", hue="half", ax=ax,
                    palette=pal2, legend=False, width=0.45,
                    medianprops=dict(color=PALETTE["red"], linewidth=2))
        sns.stripplot(data=long_sh, x="half", y="switch_rate", ax=ax,
                      color="grey", alpha=0.55, jitter=0.12, size=4)
        pivot2 = sh.copy()
        for _, row in pivot2.iterrows():
            ax.plot([0, 1], [row["switch_rate_first_half"], row["switch_rate_second_half"]],
                    color="grey", alpha=0.3, lw=0.8)
        ax.set_title("B  H15: Switch Rate — First vs Second Half of Trial", loc="left", fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Cluster switch rate")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    else:
        ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_12_new_hypotheses.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

# All images gennerator

def generate_figures(
    paths: Paths,
    participant_summary: pd.DataFrame,
    trials_inc: pd.DataFrame,
    pairs_inc: pd.DataFrame,
    words_inc: pd.DataFrame | None = None,
    test_results: list[TestResult] | None = None,
) -> None:
    plot_descriptive_dashboard(paths, participant_summary)
    plot_domain_comparison(paths, trials_inc)
    plot_observed_vs_null(paths, participant_summary)
    plot_within_between_irt(paths, trials_inc)
    plot_distance_irt_slopes(paths, participant_summary, pairs_inc)
    plot_position_effects(paths, pairs_inc)
    plot_fluency_relationships(paths, participant_summary)
    plot_fluency_score_relationships(paths, participant_summary)
    if words_inc is not None:
        plot_spam_heatmap(paths, words_inc)
    if test_results is not None:
        plot_hypothesis_forest(paths, test_results)
    plot_switch_rate_vs_words(paths, participant_summary)
    plot_new_hypotheses_panel(paths, trials_inc, participant_summary)