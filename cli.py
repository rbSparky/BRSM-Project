from __future__ import annotations

import argparse
import json
import sys

try:
    from .analysis import run_hypothesis_tests
    from .config import Paths
    from .data_processing import parse_raw, prepare_analysis_frames
    from .outputs import ensure_dirs, generate_figures, save_summary_json, save_tables
except ImportError:
    from analysis import run_hypothesis_tests
    from config import Paths
    from data_processing import parse_raw, prepare_analysis_frames
    from outputs import ensure_dirs, generate_figures, save_summary_json, save_tables


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Hindi fluency + SpAM analysis pipeline (final submission)."
    )
    parser.add_argument(
        "--input",
        default="responses (1).json",
        help="Path to the raw JSON export (relative paths resolved from repository root).",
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
    included, trials_inc, words_inc, pairs_inc, participant_summary = prepare_analysis_frames(
        participants, trials, words, pairs
    )

    # Pass pairs_inc to hypothesis tests so H15 can use pair-level split-half IRTs
    test_results = run_hypothesis_tests(trials_inc, participant_summary, pairs_inc=pairs_inc)

    save_tables(paths, included, trials_inc, words_inc, pairs_inc, participant_summary, test_results)
    save_summary_json(
        paths,
        raw_count=len(json.loads(paths.input_json.read_text(encoding="utf-8"))["fluency-spam"]),
        included=included,
        trials_inc=trials_inc,
        participant_summary=participant_summary,
        test_results=test_results,
    )

    # Pass words_inc and test_results for the extra figures (9, 10)
    generate_figures(
        paths,
        participant_summary,
        trials_inc,
        pairs_inc,
        words_inc=words_inc,
        test_results=test_results,
    )

    sys.stdout.write(f"Analysis complete. Outputs written to {paths.output_dir}\n")


if __name__ == "__main__":
    main()