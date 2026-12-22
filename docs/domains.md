# Equation domains and search templates

Two expressions that agree on the observed sample may require different
domains. This matters for held-out rows and for quadrature over noisy
predictors.

| Expression | Restriction to retain |
|---|---|
| `x/x` | Undefined at zero |
| `(x**2-1)/(x-1)` | Undefined at one |
| `sqrt(x)**2` | Nonnegative x |
| `exp(log(x))` | Strictly positive x |

`af.simplify` still combines ordinary algebra such as `x*x` into `x**2`.
It retains the original operations for expressions involving a symbolic
denominator, a logarithm, square root, tangent, negative or fractional
power, or variable exponent. This rule is intentionally conservative.
Even if a denominator is positive in a particular dataset, the parser
does not assume that bound holds universally. Removing a canceled term
cannot bypass column, response or strict-name checks.

Fitting and template validation evaluate these operations directly with
PyTorch. A nonfinite intermediate value invalidates that evaluation even
when an outer operation returns a finite number. Set physical constraints
on true inputs as appropriate and use direct quadrature for a nonlinear
relation whose measured predictors may fall outside its domain.

For domain-sensitive PySR equations, numerical slots follow their first
appearance. Exponents remain fixed and equal magnitudes share a slot
unless `tie=False`. Scalar groups and offsets are retained in this path.
The comparison key preserves expression structure, so a library may
contain more representatives than before. Check `library.lineage` and
`library.validate_templates(data)` before fitting. A successful check
only verifies the supplied rows at the initial parameter values.

These safeguards cannot establish a finite integral, detect every pole
between quadrature nodes or guarantee differentiability at the edge of
a domain. Standard floating-point limits apply near singularities.
Review warning messages and repeat the fit with different quadrature
settings when the support of a predictor approaches a singularity.
