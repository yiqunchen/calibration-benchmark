"""Shared validation and numerical helpers."""
from __future__ import annotations

import numbers

import numpy as np

_MAX_EXACT_COUNT = 2**53 - 1


def _counts(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    """Accept exact integral counts, rejecting coercions that conceal bad input."""
    if np.ma.isMaskedArray(value) and np.ma.getmaskarray(value).any():
        raise ValueError(f"{name} must not contain masked or missing counts")
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, received {array.shape}")
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric counts, not booleans or strings")
    # Mixed Python bool/integer sequences become integer arrays; check the input
    # before that coercion so True cannot silently become one observation.
    if any(isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat):
        raise TypeError(f"{name} must not contain boolean counts")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError(f"{name} must contain finite nonnegative counts")
    if (array != np.floor(array)).any() or (array > _MAX_EXACT_COUNT).any():
        raise ValueError(f"{name} counts must be integers no larger than 2**53 - 1")
    total = sum(int(x) for x in array.flat)
    if not 0 < total <= _MAX_EXACT_COUNT:
        raise ValueError(f"{name} total must be positive and no larger than 2**53 - 1")
    return array.astype(np.int64, copy=True)


def _real(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_int(value, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


def _rng(value=None) -> np.random.Generator:
    """Use a local stream; an explicitly supplied Generator advances in place."""
    if isinstance(value, np.random.Generator):
        return value
    if value is None:
        return np.random.default_rng()
    return np.random.default_rng(_positive_int(value, "rng seed", minimum=0))


def _interval_probs(confidence_level: float) -> tuple[float, float]:
    confidence_level = _real(confidence_level, "confidence_level")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie strictly between 0 and 1")
    tail = (1 - confidence_level) / 2
    return tail, 1 - tail


def _clip01(values):
    return np.clip(values, 0.0, 1.0)
