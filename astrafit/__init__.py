"""AstraFit — A Statistical Toolkit for Regression Analysis."""

from .data import Bound, LowerBound, UpperBound, from_arrays
from .inference import Prior
from .model import CVResult, FitResult, Model, fit, general_fit
from .selection import EquationLibrary, Results, pareto_front, rank
from .symbolic import Template, complexity, deduplicate, parameterize, simplify

__version__ = "0.1.0"
__all__ = [
    "Model",
    "fit",
    "general_fit",
    "FitResult",
    "CVResult",
    "Bound",
    "LowerBound",
    "UpperBound",
    "Prior",
    "from_arrays",
    "EquationLibrary",
    "Results",
    "rank",
    "pareto_front",
    "Template",
    "complexity",
    "deduplicate",
    "parameterize",
    "simplify",
]
