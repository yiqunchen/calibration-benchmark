"""Binary prevalence estimation for random and stratified calibration.

Use ``estimate_prevalence`` for all methods. Import simulation/evaluation/plotting helpers
from their modules as needed; importing the package creates no files or figures.
"""
from ._result import BenchmarkResult, BinaryResult, MulticlassResult
from .binary import METHODS, estimate_prevalence

__version__ = "0.1.0"
__all__ = ["estimate_prevalence", "METHODS", "BinaryResult", "MulticlassResult", "BenchmarkResult"]
