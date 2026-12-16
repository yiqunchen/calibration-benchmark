"""Binary prevalence estimation for random and stratified calibration.

Use ``estimate_prevalence`` for a binary positive-class estimate.
Use ``calibration_benchmark.multiclass.estimate_prevalence`` for class fractions
under matched sampling or label shift, including two-class problems.
Import simulation, evaluation and plotting helpers from their modules as needed.
Importing the package creates no files or figures.
"""
from ._result import BenchmarkResult, BinaryResult, MulticlassResult
from .binary import METHODS, estimate_prevalence

__version__ = "0.1.0"
__all__ = ["estimate_prevalence", "METHODS", "BinaryResult", "MulticlassResult", "BenchmarkResult"]
