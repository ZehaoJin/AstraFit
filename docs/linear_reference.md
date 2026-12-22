# An independent check of weak scatter

The [reference implementation](../benchmarks/linear_reference.py) uses
NumPy and SciPy in double precision. It imports no AstraFit code.
The [results](../benchmarks/linear_reference.json) record bias, Monte Carlo
standard error of bias, absolute errors, RMSE, coverage, interval length
and counts of misses on each side.

```sh
python -m benchmarks.linear_reference --output linear_reference.json
python -m pytest -q tests/test_linear_reference.py
```

## Design and findings

Each sample contains 40 exact standard normal predictors. The relation
has intercept 0.4, slope 1.2, independent Gaussian intrinsic scatter
and known Gaussian measurement SD 0.1. With true scatter 0.02, the
original seeds 0–99 give median joint MAP scatter **0.05060** and local
95% coverage **73/100** under the legacy prior. Integrating out both
coefficients and using the posterior median gives **0.04835** and central
95% coverage **67/100**. The bias persists under direct integration.

We separately ran seeds 1000–1999 with true scatter 0, 0.01, 0.02, 0.05,
0.1, 0.2 and 0.4. Using the same random numbers across priors and levels
makes comparisons paired. The table shows true scatter **0.02**. The
lognormal arguments are physical median and natural-log SD. Heavy-tailed
priors use the indicated scale, the exponential its mean. MAE is mean
absolute error. Each coverage fraction has denominator 1,000.

| Prior | MAP bias | MAP MAE | Local 95% | Median bias | Median MAE | Central 95% |
|---|---:|---:|---:|---:|---:|---:|
| Lognormal (0.4, 1), legacy | +0.0340 | 0.0340 | 75.2% | +0.0320 | 0.0320 | 71.0% |
| Lognormal (0.1, 1) | +0.0228 | 0.0228 | 94.0% | +0.0190 | 0.0190 | 97.0% |
| Lognormal (0.1, 2) | +0.0132 | 0.0139 | 96.1% | +0.0026 | 0.0081 | 99.8% |
| Lognormal (0.4, 2) | +0.0187 | 0.0187 | 94.7% | +0.0100 | 0.0109 | 99.1% |
| Half-t, 3 df, 0.1 | +0.0213 | 0.0213 | 93.9% | +0.0121 | 0.0127 | 99.0% |
| Half-Cauchy, 0.1 | +0.0205 | 0.0205 | 94.3% | +0.0114 | 0.0120 | 99.1% |
| Half-normal, 0.1 | +0.0218 | 0.0218 | 93.4% | +0.0125 | 0.0130 | 99.0% |
| Exponential, 0.1 | +0.0190 | 0.0190 | 94.7% | +0.0094 | 0.0107 | 99.2% |
| Half-t, 3 df, 0.4 | +0.0237 | 0.0237 | 91.9% | +0.0146 | 0.0149 | 98.6% |
| Half-Cauchy, 0.4 | +0.0236 | 0.0236 | 91.9% | +0.0145 | 0.0148 | 98.6% |

The lognormal (0.1, 2) prior reduced error at 0.02. Its local intervals
averaged 0.0919 in length, with 865 negative lower bounds. Central intervals
averaged 0.0723. At true scatter 0.1 its posterior median had RMSE 0.0320
and central coverage 89.6%, compared with 0.0226 and 95.6% for the legacy
prior. At 0.4, the half-normal scale 0.1 gave central coverage of only
67.4%. Choosing a scale from the instrument noise alone can impose a
strong assumption on the physical scatter.

At zero, central intervals under all ten continuous positive priors
exclude zero by construction. Symmetric local intervals can include zero
by extending below it. At 0.01, the legacy central interval covered
0/1,000 datasets. These results concern one fixed design with known
measurement noise. The best choice depends on the scale, the intended
summary and the loss. Reusing these simulations to choose a prior would
require new validation data to assess that choice.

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
the 2.5th, 50th and 97.5th percentiles. Repeating all 70,000 held-out
calculations with 512 panels and 14 points changed every reported point
estimate, quantile and SE by less than $3\times10^{-12}$ in response
units. Tests also compare direct physical-scale integration, independent
ridge optimization and full Hessian inversion. Numerical agreement
checks the calculation, while the simulations measure repeated-sample
behavior.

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
