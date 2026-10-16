"""Typed result containers; failures remain visible in each result."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    """Separate vector-valued container for multiclass result

    No multiclass fitting or simulation is implemented currently. 
    Possible change: This could inherit from BinaryResult.
    Tuples keep class ordering explicit.
    """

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

    def __post_init__(self) -> None:
        size = len(self.classes)
        if size < 2 or len(set(self.classes)) != size or len(self.estimate) != size:
            raise ValueError("classes must be distinct and match the estimate vector")
        if (self.ci_lower is None) != (self.ci_upper is None):
            raise ValueError("both interval endpoint vectors must be present or absent")
        if self.ci_lower is not None:
            if len(self.ci_lower) != size or len(self.ci_upper) != size:
                raise ValueError("interval endpoint vectors must match classes")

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
