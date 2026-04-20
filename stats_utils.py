from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import scipy.stats as stats

try:
    from .models import TestResult
except ImportError:
    from models import TestResult


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        i = m - rank + 1
        raw = p_values[idx] * m / i
        prev = min(prev, raw)
        adjusted[idx] = min(prev, 1.0)
    return adjusted.tolist()


def ci_mean(values: Iterable[float], alpha: float = 0.05) -> tuple[float | None, float | None]:
    arr = np.array([x for x in values if pd.notna(x)], dtype=float)
    if arr.size < 2:
        return None, None
    mean = arr.mean()
    se = stats.sem(arr)
    t_crit = stats.t.ppf(1 - alpha / 2, df=arr.size - 1)
    return float(mean - t_crit * se), float(mean + t_crit * se)


def paired_t_result(
    code: str,
    hypothesis: str,
    values_a: np.ndarray,
    values_b: np.ndarray,
    direction: str = "two-sided",
) -> TestResult:
    mask = np.isfinite(values_a) & np.isfinite(values_b)
    diffs = values_a[mask] - values_b[mask]
    n = int(diffs.size)
    if n < 2:
        return TestResult(code, hypothesis, "participants", n, float("nan"), float("nan"), direction, "t", float("nan"), None, None)
    res = stats.ttest_rel(values_a[mask], values_b[mask], alternative=direction)
    ci_low, ci_high = ci_mean(diffs)
    return TestResult(
        code,
        hypothesis,
        "participants",
        n,
        float(np.mean(diffs)),
        float(res.pvalue),
        direction,
        "t",
        float(res.statistic),
        ci_low,
        ci_high,
    )


def onesample_t_result(
    code: str,
    hypothesis: str,
    values: np.ndarray,
    popmean: float = 0.0,
    direction: str = "two-sided",
) -> TestResult:
    vals = values[np.isfinite(values)]
    n = int(vals.size)
    if n < 2:
        return TestResult(code, hypothesis, "participants", n, float("nan"), float("nan"), direction, "t", float("nan"), None, None)
    res = stats.ttest_1samp(vals, popmean=popmean, alternative=direction)
    ci_low, ci_high = ci_mean(vals - popmean)
    return TestResult(
        code,
        hypothesis,
        "participants",
        n,
        float(np.mean(vals) - popmean),
        float(res.pvalue),
        direction,
        "t",
        float(res.statistic),
        ci_low,
        ci_high,
    )


def corr_result(code: str, hypothesis: str, x: np.ndarray, y: np.ndarray, direction: str = "two-sided") -> TestResult:
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    n = int(xv.size)
    if n < 3:
        return TestResult(code, hypothesis, "participants", n, float("nan"), float("nan"), direction, "r", float("nan"), None, None)
    res = stats.pearsonr(xv, yv, alternative=direction)
    return TestResult(code, hypothesis, "participants", n, float(res.statistic), float(res.pvalue), direction, "r", float(res.statistic), None, None)