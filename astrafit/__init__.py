"""AstraFit — A Statistical Toolkit for Regression Analysis."""

from .data import Bound, LowerBound, UpperBound, from_arrays
from .inference import Prior
from .model import CVResult, FitResult, Model, fit, general_fit
from .sampling import Draws
from .population import GaussianMixture
from .selection import EquationLibrary, NestedResult, Results, pareto_front, rank
from .symbolic import Template, complexity, deduplicate, parameterize, simplify

__version__ = "1.1.0.dev0"
__all__ = [
    "Model",
    "fit",
    "general_fit",
    "FitResult",
    "Draws",
    "GaussianMixture",
    "CVResult",
    "Bound",
    "LowerBound",
    "UpperBound",
    "Prior",
    "from_arrays",
    "EquationLibrary",
    "NestedResult",
    "Results",
    "rank",
    "pareto_front",
    "Template",
    "complexity",
    "deduplicate",
    "parameterize",
    "simplify",
]
