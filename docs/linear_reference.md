# An independent check of weak scatter

A dataset can pin down a slope while leaving the intrinsic scatter uncertain. For a line with exact predictors, one can integrate out the coefficients and check the scatter calculation independently. Here the measurement standard deviation is 0.1, five times the intrinsic scatter of 0.02 in the [weak-scatter experiment](validation.md#design).

The [reference implementation](../benchmarks/linear_reference.py) uses
NumPy and SciPy in double precision. It imports no AstraFit code.
Run it from a source checkout after the [benchmark setup](../benchmarks/README.md).

```sh
python -m pytest -q tests/test_linear_reference.py
python -m benchmarks.linear_reference --output runs/linear_reference.json
```

## Design

Each sample contains 40 exact standard normal predictors. The relation
has intercept 0.4, slope 1.2, Gaussian intrinsic scatter and independent
Gaussian measurement noise with known SD 0.1. Seeds 0–99 at true scatter
0.02 use the same draw order as the [weak-scatter design](validation.md).
Seeds 1000–1999 cover true scatter 0, 0.01, 0.02, 0.05, 0.1, 0.2 and 0.4.
Using the same random numbers across priors and levels makes comparisons
paired.

The report compares ten priors and gives two summaries for each.
`log_map` uses the joint mode and a symmetric local 95% interval.
`marginal_median` uses the marginal posterior median and a central 95%
interval. Compare bias, Monte Carlo error, RMSE, interval length,
coverage and the counts of misses on each side. At true scatter zero,
central intervals under continuous positive priors necessarily exclude
the truth. A symmetric interval can include zero by extending to
negative values. Check the count of negative lower bounds before
interpreting apparent coverage at this boundary.

## Calculation

Let $X$ contain an intercept and the predictor, $z=\log s$ and
$v=0.1^2+s^2$. Take independent $N(0,10^2)$ priors on both coefficients.
For $C=vI+100XX^\top$ and $q=y^\top C^{-1}y$, the joint log posterior
maximized over coefficients and the log posterior integrated over them
are, up to constants,

$$
L_{\mathrm{profile}}(z)=-\tfrac12(n\log v+q)+\log p_z(z),
\qquad
L_{\mathrm{marginal}}(z)=-\tfrac12(\log|C|+q)+\log p_z(z).
$$

Here $p_z(z)=e^z p_s(e^z)$. A thin SVD of $X$ supplies the two
nontrivial covariance eigenvalues. The joint MAP columns use
$\hat s=\exp(\arg\max L_{\mathrm{profile}})$. The symmetric local intervals
use the physical delta-method SE $\hat s/\sqrt{-L''_{\mathrm{profile}}}$,
equivalent to extracting the log-scatter variance from the full inverse
Hessian. We leave lower bounds unclipped to expose boundary problems.

For posterior quantiles we integrate the marginal density using ten-point
Gauss–Legendre quadrature in each of 256 panels over
$-26\leq\log(s/0.1)\leq6$. Bisection within the selected panel gives
the 2.5th, 50th and 97.5th percentiles.

To check numerical accuracy for a new prior, compare `reference` with
a denser rule on the same data, for example `panels=512, order=14`.
The [reference tests](../tests/test_linear_reference.py) compare direct
physical-scale integration, independent ridge optimization and full
Hessian inversion. Numerical agreement checks the calculation. Repeated
simulations measure sampling behavior.

To add a candidate, pass a dictionary to `study` or
`reference(x, y, priors)`. Custom `Prior` objects receive functions
for log density in $z$ and its first two derivatives. Use smooth priors
and verify quadrature resolution and mode location for new shapes.

```python
from benchmarks import linear_reference as ref

priors = ref.candidates()
priors["extra"] = ref.half_t(scale=0.2, df=5)
report = ref.study(range(1000, 2000), 0.02, priors)
print(report["extra"])
```
