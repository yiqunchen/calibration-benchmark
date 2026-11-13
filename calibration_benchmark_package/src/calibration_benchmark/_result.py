"""Typed result containers; failures remain visible in each result."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite, nan
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class BinaryResult:
    """One method on one dataset, reporting the probability of class 1.

    Raw corrections and Wald intervals can be outside [0, 1]. None endpoints
    mean no interval was requested; NaN endpoints mean an interval failed.
    ``status`` and ``diagnostics`` must accompany estimates in research exports.
    The dataclass is frozen, but the settings/diagnostics dictionaries are mutable.
    """

    estimate: float
    ci_lower: float | None
    ci_upper: float | None
    estimand: str
    method: str
    source_label: str
    interval_kind: str
    confidence_level: float
    classes: tuple[int, ...] = (1,)
    settings: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return an independent, recursively copied record for tabular export."""
        return asdict(self)


@dataclass(frozen=True)
class MulticlassResult:
    """Vector estimates, marginal intervals, and classwise failure details."""

    estimate: tuple[float, ...]
    ci_lower: tuple[float, ...] | None
    ci_upper: tuple[float, ...] | None
    estimand: str
    method: str
    source_label: str
    interval_kind: str
    confidence_level: float
    classes: tuple[int, ...]
    settings: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    interval_available: tuple[bool, ...] = field(init=False)
    failure_reason: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        size = len(self.classes)
        if size < 2 or len(set(self.classes)) != size or len(self.estimate) != size:
            raise ValueError("classes must be distinct and match the estimate vector")
        if (self.ci_lower is None) != (self.ci_upper is None):
            raise ValueError("both interval endpoint vectors must be present or absent")
        if self.ci_lower is not None:
            if len(self.ci_lower) != size or len(self.ci_upper) != size:
                raise ValueError("interval endpoint vectors must match classes")

        # Availability depends on the endpoints; a missing point is reported separately.
        flags = ((False,) * size if self.ci_lower is None else tuple(
            isfinite(lo) and isfinite(hi) and lo <= hi for lo, hi in zip(self.ci_lower, self.ci_upper)
        ))
        method_failure = self.diagnostics.get("failure_reason", "")
        reasons = []
        for index, point in enumerate(self.estimate):
            problems = []
            if not isfinite(point):
                problems.append("nonfinite point estimate")
            if self.ci_lower is not None and not flags[index]:
                lo, hi = self.ci_lower[index], self.ci_upper[index]
                problems.append("nonfinite interval endpoint" if not (isfinite(lo) and isfinite(hi))
                                else "interval endpoints out of order")
            reasons.append((method_failure or "; ".join(problems)) if problems else "")
        object.__setattr__(self, "interval_available", flags)
        object.__setattr__(self, "failure_reason", tuple(reasons))
        # The label-shift study clears both endpoints of a failed class interval.
        if self.settings.get("population") == "label_shift" and self.ci_lower is not None and not all(flags):
            for field_name in ("ci_lower", "ci_upper"):
                bounds = tuple(x if valid else nan for x, valid in zip(getattr(self, field_name), flags))
                object.__setattr__(self, field_name, bounds)

    def to_dict(self) -> dict[str, Any]:
        """Return an independent record; this container provides no estimator."""
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkResult:
    """Matched replicate tables, counts, diagnostics, and reproducible settings."""

    replicates: pd.DataFrame
    counts: pd.DataFrame
    diagnostics: pd.DataFrame
    config: dict[str, Any]
