from __future__ import annotations

import argparse
import json
import sys

from .analysis import run_hypothesis_tests
from .config import Paths
from .data_processing import parse_raw, prepare_analysis_frames
from .outputs import ensure_dirs, generate_figures, save_summary_json, save_tables


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the modular Hindi fluency + SpAM analysis pipeline.")
    parser.add_argument(
        "--input",
        default="responses (1).json",
        help="Path to the raw JSON export. Relative paths are resolved from the repository root.",
    )
    parser.add_argument(
        "--output",
        default="code/output",
        help="Directory for generated tables, figures, and summary JSON.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    paths = Paths.from_args(args.input, args.output)
    if not paths.input_json.exists():
        raise SystemExit(f"Input file not found: {paths.input_json}")

    ensure_dirs(paths)
    participants, trials, words, pairs = parse_raw(paths.input_json)
    included, trials_inc, words_inc, pairs_inc, participant_summary = prepare_analysis_frames(participants, trials, words, pairs)
    test_results = run_hypothesis_tests(trials_inc, participant_summary)
    save_tables(paths, included, trials_inc, words_inc, pairs_inc, participant_summary, test_results)
    save_summary_json(
        paths,
        raw_count=len(json.loads(paths.input_json.read_text())["fluency-spam"]),
        included=included,
        trials_inc=trials_inc,
        participant_summary=participant_summary,
        test_results=test_results,
    )
    generate_figures(paths, participant_summary, trials_inc, pairs_inc)
    sys.stdout.write(f"Analysis complete. Outputs written to {paths.output_dir}\n")

