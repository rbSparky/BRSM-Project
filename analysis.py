from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .config import COMMON_DOMAINS
    from .models import TestResult
    from .stats_utils import benjamini_hochberg, corr_result, onesample_t_result, paired_t_result
except ImportError:
    from config import COMMON_DOMAINS
    from models import TestResult
    from stats_utils import benjamini_hochberg, corr_result, onesample_t_result, paired_t_result


def run_hypothesis_tests(
    trials_inc: pd.DataFrame,
    participant_summary: pd.DataFrame,
    pairs_inc: pd.DataFrame | None = None,
) -> list[TestResult]:
    results: list[TestResult] = []

    #  H1: consecutive responses are closer than chance
    results.append(
        onesample_t_result(
            "H1",
            "Consecutive responses are spatially closer than chance (observed minus null < 0).",
            participant_summary["observed_minus_null_consecutive_distance"].to_numpy(dtype=float),
            popmean=0.0,
            direction="less",
        )
    )

    # H2: within-cluster IRTs shorter than between-cluster 
    within_between = (
        trials_inc.groupby("subject_id")
        .agg(
            mean_within=("mean_within_cluster_irt_ms", "mean"),
            mean_between=("mean_between_cluster_irt_ms", "mean"),
        )
        .reset_index()
    )
    results.append(
        paired_t_result(
            "H2",
            "Within-cluster transitions have shorter IRTs than between-cluster transitions.",
            within_between["mean_within"].to_numpy(dtype=float),
            within_between["mean_between"].to_numpy(dtype=float),
            direction="less",
        )
    )

    #  H3: larger transition distance → slower next retrieval 
    results.append(
        onesample_t_result(
            "H3",
            "Participant-level slopes relating transition distance to log IRT are positive.",
            participant_summary["transition_distance_irt_slope"].to_numpy(dtype=float),
            popmean=0.0,
            direction="greater",
        )
    )

    #  H4: retrieval speed decreases over serial position 
    results.append(
        onesample_t_result(
            "H4",
            "Participant-level slopes relating serial position to log IRT are positive.",
            participant_summary["irt_position_slope"].to_numpy(dtype=float),
            popmean=0.0,
            direction="greater",
        )
    )

    #  H5: retrieval spreads spatially over serial position 
    results.append(
        onesample_t_result(
            "H5",
            "Participant-level slopes relating serial position to consecutive distance are positive.",
            participant_summary["distance_position_slope"].to_numpy(dtype=float),
            popmean=0.0,
            direction="greater",
        )
    )

    #  H6: words in tighter neighborhoods retrieved faster 
    results.append(
        onesample_t_result(
            "H6",
            "Participant-level slopes relating neighborhood distance to local word latency are positive.",
            participant_summary["local_neighborhood_irt_slope"].to_numpy(dtype=float),
            popmean=0.0,
            direction="greater",
        )
    )

    #  H7: tighter mean neighborhoods → more total words 
    results.append(
        corr_result(
            "H7",
            "Participants with tighter mean neighborhoods produce more total words.",
            participant_summary["mean_knn_distance"].to_numpy(dtype=float),
            participant_summary["total_words"].to_numpy(dtype=float),
            direction="less",
        )
    )

    #  H8: shorter mean IRT → more total words 
    results.append(
        corr_result(
            "H8",
            "Participants with shorter mean transition IRTs produce more total words.",
            participant_summary["mean_transition_irt_ms"].to_numpy(dtype=float),
            participant_summary["total_words"].to_numpy(dtype=float),
            direction="less",
        )
    )

    #  H9: self-rated Hindi fluency → more total words 
    results.append(
        corr_result(
            "H9",
            "Higher self-rated Hindi fluency predicts more total words.",
            participant_summary["fluency_score"].to_numpy(dtype=float),
            participant_summary["total_words"].to_numpy(dtype=float),
            direction="greater",
        )
    )

    #  H10: self-rated Hindi fluency → shorter mean IRT 
    results.append(
        corr_result(
            "H10",
            "Higher self-rated Hindi fluency predicts shorter mean transition IRTs.",
            participant_summary["fluency_score"].to_numpy(dtype=float),
            participant_summary["mean_transition_irt_ms"].to_numpy(dtype=float),
            direction="less",
        )
    )

    #  H11: animals elicit more words than foods 
    animals_foods = (
        trials_inc.loc[trials_inc["domain"].isin(COMMON_DOMAINS)]
        .pivot(index="subject_id", columns="domain", values="n_words")
        .reset_index()
    )
    results.append(
        paired_t_result(
            "H11",
            "Animals elicit more words than foods.",
            animals_foods["animals"].to_numpy(dtype=float),
            animals_foods["foods"].to_numpy(dtype=float),
            direction="greater",
        )
    )

    #  H12: animals yield tighter neighborhoods than foods 
    animals_foods_knn = (
        trials_inc.loc[trials_inc["domain"].isin(COMMON_DOMAINS)]
        .pivot(index="subject_id", columns="domain", values="mean_knn_distance")
        .reset_index()
    )
    results.append(
        paired_t_result(
            "H12",
            "Animals yield tighter neighborhoods than foods (smaller mean neighborhood distance).",
            animals_foods_knn["animals"].to_numpy(dtype=float),
            animals_foods_knn["foods"].to_numpy(dtype=float),
            direction="less",
        )
    )

    #  H13: higher switch rate → fewer total words 
   
    results.append(
        corr_result(
            "H13",
            "Higher cluster-switch rate predicts fewer total words produced (foraging cost hypothesis).",
            participant_summary["switch_rate"].to_numpy(dtype=float),
            participant_summary["total_words"].to_numpy(dtype=float),
            direction="less",
        )
    )

    #  H14: animals domain has lower switch rate than foods 
    
    animals_foods_switch = (
        trials_inc.loc[trials_inc["domain"].isin(COMMON_DOMAINS)]
        .pivot(index="subject_id", columns="domain", values="switch_rate")
        .reset_index()
    )
    if "animals" in animals_foods_switch.columns and "foods" in animals_foods_switch.columns:
        results.append(
            paired_t_result(
                "H14",
                "Animals domain has a lower cluster-switch rate than foods (denser subcategory structure).",
                animals_foods_switch["animals"].to_numpy(dtype=float),
                animals_foods_switch["foods"].to_numpy(dtype=float),
                direction="less",
            )
        )

    #  H15: first-half IRTs shorter than second-half IRTs 
    
    if pairs_inc is not None and not pairs_inc.empty:
        pairs_work = pairs_inc.copy()
        pairs_work["half"] = np.where(pairs_work["transition_prop"] <= 0.5, "first", "second")
        half_summary = (
            pairs_work.groupby(["subject_id", "half"])["irt_ms"]
            .mean()
            .reset_index()
            .pivot(index="subject_id", columns="half", values="irt_ms")
            .reset_index()
        )
        if "first" in half_summary.columns and "second" in half_summary.columns:
            results.append(
                paired_t_result(
                    "H15",
                    "Mean IRT in the first half of each trial is shorter than in the second half (temporal depletion).",
                    half_summary["first"].to_numpy(dtype=float),
                    half_summary["second"].to_numpy(dtype=float),
                    direction="less",
                )
            )

    #  FDR correction across all tests 
    adjusted = benjamini_hochberg([x.p_value for x in results])
    for result, adj in zip(results, adjusted):
        result.adjusted_p = float(adj)

    return results