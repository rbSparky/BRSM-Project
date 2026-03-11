from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TestResult:
    code: str
    hypothesis: str
    unit: str
    n: int
    estimate: float
    p_value: float
    direction: str
    stat_label: str
    stat_value: float
    ci_low: float | None
    ci_high: float | None
    adjusted_p: float | None = None

