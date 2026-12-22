# AstraFit documentation preview

Follow the [build instructions](#maintenance), then open `website/dist/index.html` in a current browser. The static pages need no web server or network connection. The builder only formats text. It never reads a data file, evaluates an equation, or runs Python.

When the source includes the walkthrough MP4, open **Guide** and select **Watch the nonlinear fit** to play it offline.

## Search and copy

Choose **Search docs** in the header or press `/` outside a text field. You can also use Ctrl+K or Cmd+K. Search all guides, the changelog and the builder by topic or function name. Use the arrow keys and Enter to open a section, or Esc to close the search. The **More guides** links connect each documentation page to the other topics.

Each Python and shell example has a **Copy code** button. It copies just the code and preserves indentation. If the browser denies clipboard access, the selected code can still be copied manually.

## Try the fit builder

1. Start from the notebook example or select **Blank equation**.
2. Enter the right-hand side with explicit multiplication and Python-style powers. Use **+ Predictor** or **+ Coefficient** to accept a suggested name or enter a custom identifier. Click a name in the table to rename all uses without losing its settings.
3. Check the response, predictor and coefficient roles. Choose error formats, predictor constraints, coefficient bounds, and fit options. The CSV path is part of the generated script. Set it relative to the directory where you will run Python.
4. **Copy raw** copies the right-hand side without quotes. **Copy LaTeX** copies the mean equation with the response and equals sign, without math delimiters. **Copy code** copies a Python script.

The generated script passes explicit coefficient names and `strict_names=True`. AstraFit reserves `intrinsic_scatter` as a fitted quantity. Use a different name for coefficients. The notebook preset looks for `synthetic_data.csv` in the current working directory and then in `examples/`. Install AstraFit 1.2.2 to use all builder options. Install the plot extra for residual plots.

For a MAP fit select **Joint posterior** under **Uncertainty intervals**. The default blocked sampler adds a separate step for free intrinsic scatter. For historical chains choose **Mixed** (v1.2.1) or **Random walk** (earlier versions). Review the printed diagnostics before using any intervals.

### Restrict the predictor domain

To reproduce the three rules in the animation, start with the notebook equation. Use data that follow these additional physical assumptions when you run the script.

1. Under **Variables & limits**, keep the minimum and maximum of `x_3` at 0 and 1.
2. Expand **Gaps & physical domain**. In **Excluded intervals**, enter `{"x_3": [[0.4, 0.6]]}`. This gap leaves both endpoints eligible. Put multiple intervals under a single key and use `null` for an unbounded end.
3. In **Allowed region**, enter `x_2**2 + x_3**2 <= 1`. Check the generated `def allowed(x)` function and `domain=allowed` in the Python preview.

For custom columns, use the predictor names shown in the table. Renaming a predictor updates both fields. Enter one comparison per line. Choose **All comparisons** for AND or **Any comparison** for OR. The resulting region always intersects the limits and exclusions. Use arithmetic, parentheses, numbers and `<`, `<=`, `>` or `>=`. For more complex logic, edit the generated function in Python following the [callback contract](../docs/domains.md#callback-contract).

The builder selects quadrature while a gap or comparison is present. Clear both fields to restore the previous integration setting. Select **Fit diagnostics** and **Check integration** to inspect the fit when you run the script. The builder checks syntax only. It has no access to your data.

### Choose a compute device

Open **Device, optimization &amp; integration**. The default CPU setting leaves the device argument out of the script. Choose **NVIDIA CUDA** to add `device="cuda"` for the current GPU. For a specific GPU, enter its zero-based index among the devices visible to PyTorch. For example, entering 0 adds `device="cuda:0"`. CUDA requires a compatible NVIDIA driver and a CUDA-enabled PyTorch installation. The builder does not inspect your hardware. AstraFit checks availability when the script runs and raises an error if the selected device is unavailable.

### Choose a scatter prior

Leave **Fixed intrinsic scatter** empty and choose **MAP**. The default lognormal has median 0.4 in response units and a natural-log SD of 1. Select **Half-Cauchy** to specify its scale using the same median field. Use a scale appropriate to the scientific problem. The half-Cauchy gives more weight to very small scatter and has a heavy tail. Exact detections that the model can interpolate may make this fit invalid.

Select **Compare scatter priors at the same median** to refit with lognormal SDs 1 and 2 and a half-Cauchy. Inspect the scatter estimates and warnings together. See the [matched simulations](../docs/scatter-priors.md). Maximum likelihood and fixed scatter omit the scatter prior. Fixing scatter at zero requires positive response errors on every row.

### Configure a single-equation fit

| Where | Options |
|---|---|
| **Coefficient settings** | Set starting values, fixed values, or normal MAP priors. Fixed coefficients cannot also have starts, bounds or priors. |
| **Predictor population** | Fit a Gaussian with full or diagonal covariance, or enter [fixed mixture](../docs/observation.md) weights, means and covariances as JSON arrays. Verify the displayed order of noisy predictors against the calibration. |
| **Device, optimization &amp; integration** | Choose CPU or NVIDIA CUDA. Set optimizer starts, iteration limit, prefit, comparison scores, random seed and Sobol samples. Cross-validation uses its own default seed. |
| **Outliers &amp; response limits** | Specify both an outlier probability in (0, 1) and a width ratio greater than one for robust scatter. The censoring column accepts `detected`, `upper` and `lower`. Limits need symmetric response errors. Each training split needs a detection. |
| **Uncertainty intervals** | Choose a pairs bootstrap or joint posterior sampling. The script prints diagnostics and withholds posterior intervals when convergence checks fail. Predictive intervals simulate new responses at the supplied predictor measurements before censoring. See the [sampling guide](../docs/sampling.md). |
| **Include in the script** | Request summaries, LaTeX, fit statistics, fitted predictions, diagnostics, latent predictor estimates, an integration check and a residual plot. |

The builder covers one equation and standard CSV error columns. For custom prior functions, population reference priors, instrument covariance, linear contrasts, or predefined fold labels, use the [Python API](../docs/api.md). For PySR imports, parallel comparisons, checkpoints or nested validation, see [Comparing equations](../docs/comparison.md).

## Maintenance

Use Python 3.11 or newer for the website tools, with Beautiful Soup 4, Pandoc and Node.js. Set the `PANDOC` and `NODE` environment variables to the executable paths if needed. Run both commands from the AstraFit root.

```sh
python website/build_docs.py
python website/check_docs.py
```

Edit the builder markup in `website/builder.html`. Edit behavior, expression formatting, search and styles in `website/static/`. The build writes `website/dist/` using the root README, all `docs/*.md` pages and the changelog when present. It regenerates the search index, rewrites local links and includes examples, citation metadata, the license, and linked benchmark and test files. The builder uses native MathML and the pages can be opened directly from disk.

The build rewrites guide links in the bundled example notebook for the offline HTML site and preserves the source notebook. The checker validates notebook and site links, anchors, search results and code copies. It runs `check.cjs` with simulated controls and a mock clipboard, then parses the generated Python scripts. It does not execute any generated fits or deploy the site.
