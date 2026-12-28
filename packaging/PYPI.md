# AstraFit

Fit a relation when both axes have measurement errors. AstraFit supports
linear and nonlinear equations, asymmetric uncertainties, censored responses,
intrinsic scatter and physical limits on predictors. Use CPU or NVIDIA CUDA.

## Install

Use Python 3.10 or newer. For optional plotting support, install
`astrafit[plot]` in place of `astrafit`.

```sh
python -m pip install astrafit
```

## Fit a line

This example generates noisy measurements of a latent predictor. The
columns `x_std` and `y_std` give measurement standard deviations.

```python
import astrafit as af
import numpy as np

rng = np.random.default_rng(42)
true_x = rng.normal(size=120)
data = {
    "x": true_x + rng.normal(0, 0.10, size=120),
    "x_std": 0.10,
    "y": 0.4 + 1.2 * true_x + rng.normal(0, 0.20, size=120)
         + rng.normal(0, 0.05, size=120),
    "y_std": 0.05,
}
result = af.fit("a + b*x", data)
print(result.summary())
```

Check convergence, the assumed predictor population and the prior on
intrinsic scatter before interpreting uncertainties. For nonlinear fits,
compare integration methods before ranking candidate equations.

- [Notebook with worked examples](https://github.com/ZehaoJin/AstraFit/blob/main/examples/getting_started.ipynb)
- [Offline Fit Builder](https://github.com/ZehaoJin/AstraFit/blob/main/website/README.md)
- [API reference](https://github.com/ZehaoJin/AstraFit/blob/main/docs/api.md)
- [Statistical method and limitations](https://github.com/ZehaoJin/AstraFit/blob/main/docs/method.md)
- [Citation](https://github.com/ZehaoJin/AstraFit/blob/main/CITATION.cff)
