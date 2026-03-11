from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import COMMON_DOMAINS, Paths
from .models import TestResult


sns.set_theme(style="whitegrid", font_scale=1.0)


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
    pd.DataFrame([vars(x) for x in test_results]).to_csv(paths.tables_dir / "hypothesis_tests.csv", index=False)


def save_summary_json(paths: Paths, raw_count: int, included: pd.DataFrame, trials_inc: pd.DataFrame, participant_summary: pd.DataFrame, test_results: list[TestResult]) -> None:
    summary = {
        "n_raw_participants": int(raw_count),
        "n_included": int(included.shape[0]),
        "n_trial_rows": int(trials_inc.shape[0]),
        "mean_total_words": float(participant_summary["total_words"].mean()),
        "sd_total_words": float(participant_summary["total_words"].std(ddof=1)),
        "mean_transition_irt_ms": float(participant_summary["mean_transition_irt_ms"].mean()),
        "sd_transition_irt_ms": float(participant_summary["mean_transition_irt_ms"].std(ddof=1)),
        "top_hypothesis": min(test_results, key=lambda x: x.adjusted_p if x.adjusted_p is not None else 1.0).code,
    }
    paths.summary_json.write_text(json.dumps(summary, indent=2))


def plot_distributions(paths: Paths, participant_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    sns.histplot(participant_summary["total_words"], kde=True, ax=axes[0], color="#3b6fb6")
    axes[0].set_title("Total Words per Participant")
    axes[0].set_xlabel("Total words across main domains")

    sns.boxplot(y=participant_summary["mean_transition_irt_ms"], ax=axes[1], color="#7fbf7f")
    sns.stripplot(y=participant_summary["mean_transition_irt_ms"], ax=axes[1], color="black", alpha=0.6, size=4)
    axes[1].set_title("Mean Transition IRT")
    axes[1].set_ylabel("Milliseconds")

    sns.violinplot(y=participant_summary["mean_knn_distance"], ax=axes[2], color="#d3a15b", inner="box")
    axes[2].set_title("Mean Neighborhood Distance")
    axes[2].set_ylabel("Normalized SpAM distance")

    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_1_descriptives.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_domain_counts(paths: Paths, trials_inc: pd.DataFrame) -> None:
    common = trials_inc.loc[trials_inc["domain"].isin(COMMON_DOMAINS)].copy()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.boxplot(data=common, x="domain", y="n_words", hue="domain", ax=ax, palette=["#4C78A8", "#F58518"], legend=False)
    sns.stripplot(data=common, x="domain", y="n_words", ax=ax, color="black", alpha=0.65, jitter=0.12, size=4)
    ax.set_title("Animals vs Foods: Words Produced")
    ax.set_xlabel("")
    ax.set_ylabel("Words in 60 seconds")
    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_2_domain_word_counts.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_observed_vs_null(paths: Paths, participant_summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.histplot(participant_summary["observed_minus_null_consecutive_distance"], kde=True, ax=ax, color="#4C9F70")
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Observed Minus Null Consecutive Distance")
    ax.set_xlabel("Negative values = tighter-than-chance retrieval paths")
    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_3_observed_vs_null.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_within_between_irt(paths: Paths, trials_inc: pd.DataFrame) -> None:
    subset = trials_inc[["subject_id", "mean_within_cluster_irt_ms", "mean_between_cluster_irt_ms"]].dropna()
    long = subset.melt(id_vars="subject_id", var_name="transition_type", value_name="irt_ms")
    mapping = {
        "mean_within_cluster_irt_ms": "Within cluster",
        "mean_between_cluster_irt_ms": "Between clusters",
    }
    long["transition_type"] = long["transition_type"].map(mapping)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.boxplot(data=long, x="transition_type", y="irt_ms", hue="transition_type", ax=ax, palette=["#2E86AB", "#C3423F"], legend=False)
    sns.stripplot(data=long, x="transition_type", y="irt_ms", ax=ax, color="black", alpha=0.45, jitter=0.12, size=3)
    ax.set_title("Within- vs Between-Cluster Transition IRTs")
    ax.set_xlabel("")
    ax.set_ylabel("Milliseconds")
    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_4_within_between_irt.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_distance_irt_relation(paths: Paths, participant_summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.violinplot(y=participant_summary["transition_distance_irt_slope"], ax=ax, color="#A7C7E7", inner="box")
    sns.stripplot(y=participant_summary["transition_distance_irt_slope"], ax=ax, color="black", alpha=0.65, size=4)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Participant-Level Distance -> IRT Slopes")
    ax.set_xlabel("")
    ax.set_ylabel("Slope of log(IRT) on consecutive distance")
    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_5_distance_irt_relation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_position_effects(paths: Paths, pairs_inc: pd.DataFrame) -> None:
    binned = pairs_inc.copy()
    binned["position_bin"] = pd.cut(binned["transition_prop"], bins=np.linspace(0, 1, 6), include_lowest=True)
    summary = binned.groupby("position_bin").agg(mean_irt=("irt_ms", "mean"), mean_distance=("distance", "mean")).reset_index()
    x = range(len(summary))
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()
    ax1.plot(x, summary["mean_irt"], marker="o", color="#4C78A8")
    ax2.plot(x, summary["mean_distance"], marker="s", color="#F58518")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels([str(i + 1) for i in range(len(summary))])
    ax1.set_xlabel("Transition-position quintile")
    ax1.set_ylabel("Mean IRT (ms)", color="#4C78A8")
    ax2.set_ylabel("Mean consecutive distance", color="#F58518")
    ax1.set_title("Retrieval Slows and Spreads Out Over Time")
    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_6_position_effects.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fluency_relationships(paths: Paths, participant_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.regplot(data=participant_summary, x="mean_knn_distance", y="total_words", ax=axes[0], scatter_kws={"s": 36, "alpha": 0.7}, line_kws={"color": "#C3423F"})
    axes[0].set_title("Tighter Neighborhoods, More Words")
    axes[0].set_xlabel("Mean neighborhood distance")
    axes[0].set_ylabel("Total words")

    sns.regplot(data=participant_summary, x="fluency_score", y="total_words", ax=axes[1], scatter_kws={"s": 36, "alpha": 0.7}, line_kws={"color": "#2E8B57"})
    axes[1].set_title("Self-rated Hindi Fluency vs Output")
    axes[1].set_xlabel("Hindi fluency composite")
    axes[1].set_ylabel("Total words")
    fig.tight_layout()
    fig.savefig(paths.figures_dir / "figure_7_fluency_relationships.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_figures(paths: Paths, participant_summary: pd.DataFrame, trials_inc: pd.DataFrame, pairs_inc: pd.DataFrame) -> None:
    plot_distributions(paths, participant_summary)
    plot_domain_counts(paths, trials_inc)
    plot_observed_vs_null(paths, participant_summary)
    plot_within_between_irt(paths, trials_inc)
    plot_distance_irt_relation(paths, participant_summary)
    plot_position_effects(paths, pairs_inc)
    plot_fluency_relationships(paths, participant_summary)
