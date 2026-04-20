from __future__ import annotations

from dataclasses import dataclass, field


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

    def significance_label(self) -> str:
        p = self.adjusted_p if self.adjusted_p is not None else self.p_value
        if p < 0.001:
            return "***"
        elif p < 0.01:
            return "**"
        elif p < 0.05:
            return "*"
        else:
            return "ns"