from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .config import INCLUDE_HI_READ_MIN, NULL_PERMUTATIONS, RNG_SEED
except ImportError:
    from config import INCLUDE_HI_READ_MIN, NULL_PERMUTATIONS, RNG_SEED


# Small helpers

def normalize_language(name: str | None) -> str | None:
    if name is None:
        return None
    return re.sub(r"\s+", " ", str(name).strip().lower())


def parse_json_text(value):
    if isinstance(value, str):
        return json.loads(value)
    return value


def normalize_word(word: str) -> str:
    word = str(word).strip()
    return re.sub(r"\s+", " ", word)


def final_positions(droppedwords: list[dict]) -> dict[int, dict]:
    """Return the last recorded position for every tagged word."""
    latest: dict[int, dict] = {}
    for item in droppedwords:
        match = re.search(r"(\d+)$", str(item.get("id", "")))
        if not match:
            continue
        tag = int(match.group(1))
        latest[tag] = {
            "word": normalize_word(item.get("word", "")),
            "x_norm": float(item["x_norm"]),
            "y_norm": float(item["y_norm"]),
        }
    return latest


def euclidean(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def components_from_threshold(
    tags: list[int],
    dist_map: dict[tuple[int, int], float],
    threshold: float,
) -> dict[int, int]:
    adjacency: dict[int, set[int]] = {tag: set() for tag in tags}
    for i, tag_i in enumerate(tags):
        for tag_j in tags[i + 1:]:
            d = dist_map[(tag_i, tag_j)]
            if d <= threshold:
                adjacency[tag_i].add(tag_j)
                adjacency[tag_j].add(tag_i)

    component_id: dict[int, int] = {}
    current = 0
    for tag in tags:
        if tag in component_id:
            continue
        current += 1
        stack = [tag]
        component_id[tag] = current
        while stack:
            node = stack.pop()
            for nbr in adjacency[node]:
                if nbr not in component_id:
                    component_id[nbr] = current
                    stack.append(nbr)
    return component_id


def safe_numeric_mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None and not pd.isna(v)]
    if not vals:
        return None
    return float(np.mean(vals))


def linear_slope(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    if xv.size < 3 or np.allclose(np.std(xv), 0.0):
        return None
    slope, _intercept = np.polyfit(xv, yv, 1)
    return float(slope)


# Main parsing function

def parse_raw(raw_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))["fluency-spam"]

    participant_rows: list[dict] = []
    trial_rows: list[dict] = []
    word_rows: list[dict] = []
    pair_rows: list[dict] = []

    for record in raw.values():
        subject_id = int(record["subject_id"])
        info: dict = {
            "subject_id": subject_id,
            "first_language": None,
            "languages_list": [],
            "language_count": None,
            "hindi_confidence": None,
            "hindi_acquisition": None,
            "Hi_Read": None,
            "Hi_Write": None,
            "En_Read": None,
            "En_Write": None,
            "age": None,
            "gender": None,
            "education": None,
            "dominant_hand": None,
            "alert_time": None,
            "state_ut": None,
            "strategies": None,
            "other_info": None,
        }

        vft_trials: dict = {}
        spam_trials: dict = {}

        for trial in record["data"]:
            if trial.get("typeoftrial") == "insights":
                info["Hi_Read"] = pd.to_numeric(trial.get("Hi_Read"), errors="coerce")
                info["Hi_Write"] = pd.to_numeric(trial.get("Hi_Write"), errors="coerce")
                info["En_Read"] = pd.to_numeric(trial.get("En_Read"), errors="coerce")
                info["En_Write"] = pd.to_numeric(trial.get("En_Write"), errors="coerce")
                info["strategies"] = trial.get("strategies")
            if trial.get("first_language") is not None:
                info["first_language"] = trial.get("first_language")
                info["languages_list"] = [normalize_language(x) for x in (trial.get("languages_list") or [])]
                info["language_count"] = pd.to_numeric(trial.get("language_count"), errors="coerce")
            if trial.get("language_confidence"):
                info["hindi_confidence"] = pd.to_numeric(
                    trial["language_confidence"].get("Hindi"), errors="coerce"
                )
            if trial.get("language_acquisition"):
                info["hindi_acquisition"] = pd.to_numeric(
                    trial["language_acquisition"].get("Hindi"), errors="coerce"
                )
            if trial.get("age") is not None:
                info["age"] = pd.to_numeric(trial.get("age"), errors="coerce")
                info["gender"] = trial.get("gender")
                info["education"] = pd.to_numeric(trial.get("education"), errors="coerce")
            if trial.get("dominant_hand") is not None:
                info["dominant_hand"] = trial.get("dominant_hand")
                info["alert_time"] = trial.get("alert_time")
            if trial.get("state_ut") is not None:
                info["state_ut"] = trial.get("state_ut")
            if trial.get("other_info") is not None:
                info["other_info"] = trial.get("other_info")

            if trial.get("task") == "VFT":
                domain = trial.get("domain")
                words = parse_json_text(trial["tagged_responses"])
                rts = parse_json_text(trial["response_times"])
                vft_trials[domain] = {"words": words, "rts": rts}
            if trial.get("task") == "SpAM":
                domain = trial.get("domain")
                spam_trials[domain] = final_positions(trial.get("droppedwords", []))

        info["fluency_score"] = safe_numeric_mean(
            [info["Hi_Read"], info["Hi_Write"], info["hindi_confidence"]]
        )
        info["include_main_analysis"] = bool(
            pd.notna(info["Hi_Read"])
            and float(info["Hi_Read"]) >= INCLUDE_HI_READ_MIN
            and "hindi" in set(info["languages_list"])
        )
        participant_rows.append(info)

        #  per-domain trial processing 
        for domain, vft in vft_trials.items():
            if domain == "furniture-practice" or domain not in spam_trials:
                continue
            words = vft["words"]
            rts = vft["rts"]
            coords = spam_trials[domain]
            if len(words) != len(rts):
                continue
            usable = [w for w in words if int(w["tag"]) in coords]
            if len(usable) < 2:
                continue

            tag_to_word: dict[int, str] = {}
            for idx, item in enumerate(words, start=1):
                tag = int(item["tag"])
                word = normalize_word(item["response"])
                tag_to_word[tag] = word
                if tag not in coords:
                    continue
                word_rows.append(
                    {
                        "subject_id": subject_id,
                        "domain": domain,
                        "tag": tag,
                        "word_order": idx,
                        "word": word,
                        "rt_ms": float(rts[idx - 1]),
                        "is_first_response": idx == 1,
                        "x_norm": coords[tag]["x_norm"],
                        "y_norm": coords[tag]["y_norm"],
                    }
                )

            tags = sorted(coords)
            dist_map: dict[tuple[int, int], float] = {}
            pairwise: list[float] = []
            for i, tag_i in enumerate(tags):
                p_i = (coords[tag_i]["x_norm"], coords[tag_i]["y_norm"])
                for tag_j in tags[i + 1:]:
                    p_j = (coords[tag_j]["x_norm"], coords[tag_j]["y_norm"])
                    d = euclidean(p_i, p_j)
                    dist_map[(tag_i, tag_j)] = d
                    pairwise.append(d)

            if not pairwise:
                continue

            threshold = float(np.quantile(pairwise, 0.25))
            component_id = components_from_threshold(tags, dist_map, threshold)
            component_sizes = pd.Series(component_id).value_counts().to_dict()

            # k-NN distances (k=3)
            knn_distances: dict[int, float] = {}
            for tag_i in tags:
                distances = []
                for tag_j in tags:
                    if tag_i == tag_j:
                        continue
                    key = (tag_i, tag_j) if tag_i < tag_j else (tag_j, tag_i)
                    distances.append(dist_map[key])
                distances = sorted(distances)
                k = min(3, len(distances))
                knn_distances[tag_i] = float(np.mean(distances[:k]))

            word_df_subset = [
                row
                for row in word_rows
                if row["subject_id"] == subject_id and row["domain"] == domain
            ]
            local_latency: dict[int, float] = {}
            for row in word_df_subset:
                tag = row["tag"]
                order = row["word_order"]
                neighboring = []
                if order > 1:
                    neighboring.append(row["rt_ms"])
                next_rows = [r for r in word_df_subset if r["word_order"] == order + 1]
                if next_rows:
                    neighboring.append(float(next_rows[0]["rt_ms"]))
                local_latency[tag] = float(np.mean(neighboring)) if neighboring else np.nan

            consecutive_distances: list[float] = []
            consecutive_irts: list[float] = []
            within_flags: list[bool] = []
            serial_positions: list[float] = []

            n_transitions = len(words) - 1

            for i in range(n_transitions):
                curr_tag = int(words[i]["tag"])
                next_tag = int(words[i + 1]["tag"])
                if curr_tag not in coords or next_tag not in coords:
                    continue
                key = (curr_tag, next_tag) if curr_tag < next_tag else (next_tag, curr_tag)
                dist = dist_map[key]
                irt = float(rts[i + 1])
                within = component_id[curr_tag] == component_id[next_tag]
                prop = (i + 1) / n_transitions if n_transitions > 0 else 0.5

                consecutive_distances.append(dist)
                consecutive_irts.append(irt)
                within_flags.append(within)
                serial_positions.append(prop)

                pair_rows.append(
                    {
                        "subject_id": subject_id,
                        "domain": domain,
                        "from_tag": curr_tag,
                        "to_tag": next_tag,
                        "from_word": tag_to_word.get(curr_tag, ""),
                        "to_word": tag_to_word.get(next_tag, ""),
                        "transition_order": i + 1,
                        "transition_prop": prop,
                        "irt_ms": irt,
                        "distance": dist,
                        "within_cluster": within,
                        "cluster_size_from": component_sizes.get(component_id[curr_tag], 1),
                        "mean_knn_distance_from": knn_distances.get(curr_tag, np.nan),
                        "mean_knn_distance_to": knn_distances.get(next_tag, np.nan),
                    }
                )

            #  null distribution via permutation 
            rng = random.Random(RNG_SEED + subject_id + sum(ord(c) for c in domain))
            tags_in_order = [int(item["tag"]) for item in words if int(item["tag"]) in coords]
            null_means: list[float] = []
            if len(tags_in_order) >= 3:
                for _ in range(NULL_PERMUTATIONS):
                    shuffled = tags_in_order[:]
                    rng.shuffle(shuffled)
                    dists = []
                    for a, b in zip(shuffled[:-1], shuffled[1:]):
                        key = (a, b) if a < b else (b, a)
                        dists.append(dist_map[key])
                    null_means.append(float(np.mean(dists)))
            else:
                null_means.append(float(np.mean(pairwise)))

            #  split-half switch rates (for H15 support) 
            first_half_flags = [f for f, p in zip(within_flags, serial_positions) if p <= 0.5]
            second_half_flags = [f for f, p in zip(within_flags, serial_positions) if p > 0.5]
            switch_rate_first = float(np.mean([not x for x in first_half_flags])) if first_half_flags else np.nan
            switch_rate_second = float(np.mean([not x for x in second_half_flags])) if second_half_flags else np.nan

            trial_rows.append(
                {
                    "subject_id": subject_id,
                    "domain": domain,
                    "n_words": len(words),
                    "mean_first_rt_ms": float(rts[0]),
                    "mean_transition_irt_ms": float(np.mean(rts[1:])) if len(rts) > 1 else np.nan,
                    "median_transition_irt_ms": float(np.median(rts[1:])) if len(rts) > 1 else np.nan,
                    "mean_consecutive_distance": float(np.mean(consecutive_distances)) if consecutive_distances else np.nan,
                    "mean_pairwise_distance": float(np.mean(pairwise)),
                    "distance_threshold_q25": threshold,
                    "mean_knn_distance": float(np.mean(list(knn_distances.values()))),
                    "mean_cluster_size": float(np.mean(list(component_sizes.values()))),
                    "n_clusters": len(component_sizes),
                    "switch_rate": float(np.mean([not x for x in within_flags])) if within_flags else np.nan,
                    "switch_rate_first_half": switch_rate_first,
                    "switch_rate_second_half": switch_rate_second,
                    "mean_within_cluster_irt_ms": (
                        float(np.mean([irt for irt, flag in zip(consecutive_irts, within_flags) if flag]))
                        if any(within_flags) else np.nan
                    ),
                    "mean_between_cluster_irt_ms": (
                        float(np.mean([irt for irt, flag in zip(consecutive_irts, within_flags) if not flag]))
                        if any(not x for x in within_flags) else np.nan
                    ),
                    "observed_minus_null_consecutive_distance": (
                        float(np.mean(consecutive_distances) - np.mean(null_means))
                        if consecutive_distances else np.nan
                    ),
                    "null_consecutive_distance_mean": float(np.mean(null_means)),
                    "irt_position_slope": (
                        linear_slope(np.array(serial_positions), np.log(np.array(consecutive_irts)))
                        if consecutive_irts else np.nan
                    ),
                    "distance_position_slope": (
                        linear_slope(np.array(serial_positions), np.array(consecutive_distances))
                        if consecutive_distances else np.nan
                    ),
                    "transition_distance_irt_slope": (
                        linear_slope(np.array(consecutive_distances), np.log(np.array(consecutive_irts)))
                        if consecutive_irts else np.nan
                    ),
                    "local_neighborhood_irt_slope": linear_slope(
                        np.array([knn_distances[tag] for tag in tags], dtype=float),
                        np.log(np.array([local_latency.get(tag, np.nan) for tag in tags], dtype=float)),
                    ),
                }
            )

    participants = pd.DataFrame(participant_rows).sort_values("subject_id")
    trials = pd.DataFrame(trial_rows).sort_values(["subject_id", "domain"])
    words_df = pd.DataFrame(word_rows).sort_values(["subject_id", "domain", "word_order"])
    pairs = pd.DataFrame(pair_rows).sort_values(["subject_id", "domain", "transition_order"])
    return participants, trials, words_df, pairs


def prepare_analysis_frames(
    participants: pd.DataFrame,
    trials: pd.DataFrame,
    words: pd.DataFrame,
    pairs: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    included = participants.loc[participants["include_main_analysis"]].copy()
    included_ids = set(included["subject_id"])
    trials_inc = trials.loc[trials["subject_id"].isin(included_ids)].copy()
    words_inc = words.loc[words["subject_id"].isin(included_ids)].copy()
    pairs_inc = pairs.loc[pairs["subject_id"].isin(included_ids)].copy()

    participant_summary = (
        trials_inc.groupby("subject_id")
        .agg(
            total_words=("n_words", "sum"),
            mean_words=("n_words", "mean"),
            mean_transition_irt_ms=("mean_transition_irt_ms", "mean"),
            mean_consecutive_distance=("mean_consecutive_distance", "mean"),
            mean_knn_distance=("mean_knn_distance", "mean"),
            mean_cluster_size=("mean_cluster_size", "mean"),
            switch_rate=("switch_rate", "mean"),
            switch_rate_first_half=("switch_rate_first_half", "mean"),
            switch_rate_second_half=("switch_rate_second_half", "mean"),
            observed_minus_null_consecutive_distance=("observed_minus_null_consecutive_distance", "mean"),
            irt_position_slope=("irt_position_slope", "mean"),
            distance_position_slope=("distance_position_slope", "mean"),
            transition_distance_irt_slope=("transition_distance_irt_slope", "mean"),
            local_neighborhood_irt_slope=("local_neighborhood_irt_slope", "mean"),
        )
        .reset_index()
    )
    participant_summary = participant_summary.merge(
        included[
            [
                "subject_id",
                "Hi_Read",
                "Hi_Write",
                "hindi_confidence",
                "fluency_score",
                "age",
                "gender",
                "education",
                "first_language",
            ]
        ],
        on="subject_id",
        how="left",
    )
    return included, trials_inc, words_inc, pairs_inc, participant_summary