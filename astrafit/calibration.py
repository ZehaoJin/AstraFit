"""Choose and inspect continuous scatter priors in physical response units."""

import math
from numbers import Real

from scipy.special import erfinv, ndtri


SCATTER_FAMILIES = ("lognormal", "exponential", "half_normal", "half_cauchy")
# Median in units of the distribution's scale parameter.
EXP_MEDIAN = math.log(2.0)
HALF_NORMAL_MEDIAN = float(ndtri(0.75))


def _scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _shape(family, log_sd):
    if not isinstance(family, str) or family not in SCATTER_FAMILIES:
        raise ValueError(f"Choose a scatter family from {SCATTER_FAMILIES}")
    log_sd = _scalar(log_sd, "log_sd")
    if log_sd <= 0:
        raise ValueError("log_sd must be positive")
    if family != "lognormal" and log_sd != 1.0:
        raise ValueError("log_sd only applies to the lognormal scatter prior")
    return log_sd


def calibrate_scatter(upper, *, probability=0.95, family="exponential", log_sd=1.0):
    """Return fit keywords making the prior probability of scatter <= upper equal probability.

    Set upper in the response units using external knowledge. For example,
    pass **calibrate_scatter(0.2) to fit for an exponential prior with 95%
    of its mass below 0.2. Other families are half_normal, half_cauchy and
    lognormal. Only lognormal uses log_sd, the SD in natural log units.
    This calibrates a prior quantile, not repeated-sample coverage.
    """
    upper = _scalar(upper, "upper")
    p = _scalar(probability, "probability")
    log_sd = _shape(family, log_sd)
    if upper <= 0:
        raise ValueError("upper must be positive in the response units")
    if not 0 < p < 1:
        raise ValueError("probability must lie strictly between 0 and 1")

    if p == 0.5:
        median = upper
    elif family == "exponential":
        median = upper * EXP_MEDIAN / -math.log1p(-p)
    elif family == "half_normal":
        median = upper * HALF_NORMAL_MEDIAN / (math.sqrt(2.0) * float(erfinv(p)))
    elif family == "half_cauchy":
        # Avoid evaluating tan close to its pole when p is near one.
        if p > 0.5:
            median = upper * math.tan((math.pi / 2) * (1 - p))
        else:
            median = upper / math.tan((math.pi / 2) * p)
    else:
        try:
            median = math.exp(math.log(upper) - log_sd * float(ndtri(p)))
        except OverflowError:
            median = math.inf
    if not math.isfinite(median) or median <= 0:
        raise ValueError("Calibrated scatter_median is out of range. Check units and probability")
    return dict(scatter_prior=family, scatter_median=median, scatter_log_sd=log_sd)


def scatter_prior_mass(value, *, scatter_prior=None, scatter_median=0.4, scatter_log_sd=1.0):
    """Return the prior probability of intrinsic scatter at or below value.

    Accept the same named prior keywords as fit. With no keywords use the
    default lognormal. Example: scatter_prior_mass(0.1, **calibrate_scatter(0.2)).
    """
    value = _scalar(value, "value")
    median = _scalar(scatter_median, "scatter_median")
    family = "lognormal" if scatter_prior is None else scatter_prior
    log_sd = _shape(family, scatter_log_sd)
    if value < 0 or median <= 0:
        raise ValueError("Use a nonnegative value and a positive scatter_median")
    if value == 0:
        return 0.0
    if family == "exponential":
        return -math.expm1(-EXP_MEDIAN * (value / median))
    if family == "half_normal":
        return math.erf((HALF_NORMAL_MEDIAN / math.sqrt(2.0)) * (value / median))
    if family == "half_cauchy":
        return 2 * math.atan(value / median) / math.pi
    z = (math.log(value) - math.log(median)) / log_sd
    return 0.5 * math.erfc(-z / math.sqrt(2.0))
