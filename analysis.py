from __future__ import annotations

import pandas as pd

from .config import COMMON_DOMAINS
from .models import TestResult
from .stats_utils import benjamini_hochberg, corr_result, onesample_t_result, paired_t_result


def run_hypothesis_tests(
    trials_inc: pd.DataFrame,
    participant_summary: pd.DataFrame,
) -> list[TestResult]:
    results: list[TestResult] = []

    results.append(
        onesample_t_result(
            "H1",
            "Consecutive responses are spatially closer than chance (observed minus null consecutive distance < 0).",
            participant_summary["observed_minus_null_consecutive_distance"].to_numpy(dtype=float),
            popmean=0.0,
            direction="less",
        )
    )

    within_between = (
        trials_inc.groupby("subject_id")
        .agg(mean_within=("mean_within_cluster_irt_ms", "mean"), mean_between=("mean_between_cluster_irt_ms", "mean"))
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

    results.append(
        onesample_t_result(
            "H3",
            "Participant-level slopes relating transition distance to log IRT are positive.",
            participant_summary["transition_distance_irt_slope"].to_numpy(dtype=float),
            popmean=0.0,
            direction="greater",
        )
    )
    results.append(
        onesample_t_result(
            "H4",
            "Participant-level slopes relating serial position to log IRT are positive.",
            participant_summary["irt_position_slope"].to_numpy(dtype=float),
            popmean=0.0,
            direction="greater",
        )
    )
    results.append(
        onesample_t_result(
            "H5",
            "Participant-level slopes relating serial position to consecutive distance are positive.",
            participant_summary["distance_position_slope"].to_numpy(dtype=float),
            popmean=0.0,
            direction="greater",
        )
    )
    results.append(
        onesample_t_result(
            "H6",
            "Participant-level slopes relating neighborhood distance to local word latency are positive.",
            participant_summary["local_neighborhood_irt_slope"].to_numpy(dtype=float),
            popmean=0.0,
            direction="greater",
        )
    )
    results.append(
        corr_result(
            "H7",
            "Participants with tighter mean neighborhoods produce more total words.",
            participant_summary["mean_knn_distance"].to_numpy(dtype=float),
            participant_summary["total_words"].to_numpy(dtype=float),
            direction="less",
        )
    )
    results.append(
        corr_result(
            "H8",
            "Participants with shorter mean transition IRTs produce more total words.",
            participant_summary["mean_transition_irt_ms"].to_numpy(dtype=float),
            participant_summary["total_words"].to_numpy(dtype=float),
            direction="less",
        )
    )
    results.append(
        corr_result(
            "H9",
            "Higher self-rated Hindi fluency predicts more total words.",
            participant_summary["fluency_score"].to_numpy(dtype=float),
            participant_summary["total_words"].to_numpy(dtype=float),
            direction="greater",
        )
    )
    results.append(
        corr_result(
            "H10",
            "Higher self-rated Hindi fluency predicts shorter mean transition IRTs.",
            participant_summary["fluency_score"].to_numpy(dtype=float),
            participant_summary["mean_transition_irt_ms"].to_numpy(dtype=float),
            direction="less",
        )
    )

    animals_foods = trials_inc.loc[trials_inc["domain"].isin(COMMON_DOMAINS)].pivot(index="subject_id", columns="domain", values="n_words").reset_index()
    results.append(
        paired_t_result(
            "H11",
            "Animals elicit more words than foods.",
            animals_foods["animals"].to_numpy(dtype=float),
            animals_foods["foods"].to_numpy(dtype=float),
            direction="greater",
        )
    )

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

    adjusted = benjamini_hochberg([x.p_value for x in results])
    for result, adj in zip(results, adjusted):
        result.adjusted_p = float(adj)
    return results

