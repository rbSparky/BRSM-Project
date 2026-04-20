from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


INCLUDE_HI_READ_MIN = 4
COMMON_DOMAINS = ["animals", "foods"]
RNG_SEED = 20260310
NULL_PERMUTATIONS = 2000

NEW_HYPOTHESES = ["H13", "H14", "H15"]


@dataclass(frozen=True)
class Paths:
    root: Path
    input_json: Path
    output_dir: Path
    figures_dir: Path
    tables_dir: Path
    summary_json: Path

    @classmethod
    def from_args(cls, input_json: str | Path, output_dir: str | Path) -> "Paths":
        root = Path(__file__).resolve().parent
        input_path = Path(input_json)
        if not input_path.is_absolute():
            input_path = (root / input_path).resolve()
        out_dir = Path(output_dir)
        if not out_dir.is_absolute():
            out_dir = (root / out_dir).resolve()
        return cls(
            root=root,
            input_json=input_path,
            output_dir=out_dir,
            figures_dir=out_dir / "figures",
            tables_dir=out_dir / "tables",
            summary_json=out_dir / "summary_stats.json",
        )