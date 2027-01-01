# AstraFit documentation and Fit Builder

The interactive guide and Fit Builder run offline. If you have an offline site archive, extract it and open `index.html` for the homepage, `builder.html` for Fit Builder or `flow.html` for the guide. From a source checkout, [build the site](#maintenance) first and open those files in `website/dist/`. No web server is required. Fit Builder generates Python in your browser. Your data stays on your computer and you run the fit in Python.

When the source includes the walkthrough MP4, select **Watch the fit** on the homepage or **Watch the walkthrough** in the user guide to play it offline.

## Search and AI agents

Open [AstraFit for agents](https://zehaojin.github.io/AstraFit/for-agents/) or `for-agents/index.html` in the offline archive. The project’s [plain-text index](https://zehaojin.github.io/AstraFit/llms.txt) links to the API, the skill, a capabilities file and the full guide.

When adding a page, include its title and description in `discovery.py`. The build uses that list for canonical URLs and `sitemap.xml`. Keep the homepage verification tag in place for Bing Webmaster Tools. Edit `agent_docs.py`, the [skill](../skills/astrafit/SKILL.md) and the source chapters to update the agent resources. Build and check the site before deployment.

## Interactive guide

The guide uses 2,280 synthetic measurement settings recorded with AstraFit 1.4.2. These examples illustrate how assumptions change a fit. The two noisy-x reference fits include weak-scatter cautions. Each topic links a figure to the mathematics, a Python example and implementation details.

1. **Statistical model** — Explore [measurement error and intrinsic scatter](../docs/method.md#measurement-errors), see how upper limits enter the likelihood and combine a predictor population with [physical constraints](../docs/domains.md).
2. **Fitting methodology** — Inspect the likelihood for one observation, vary a [coefficient prior](../docs/method.md#checking-prior-sensitivity) and test [when a tangent approximation breaks down](../docs/method.md#diagnosing-a-nonlinear-fit).
3. **Results and assessment** — Compare [estimates and standard errors](../docs/api.md#results) with simulation truth, distinguish three prediction targets and inspect [held-out residuals and model scores](../docs/comparison.md#choose-the-comparison-target).

**Reproduce a measurement experiment.** Three sliders select the x error, y error scale and intrinsic scatter. Choose the shape and variation of the y errors separately. Correlation requires symmetric errors with positive widths on both axes. Switch between measured points with error bars and true positions. **View CSV and Python** jumps to the first five rows and matching code. Download `data.csv` and `fit.py` and run them together with [AstraFit installed](../README.md#install). **Open in Fit Builder** carries over the error formats and the selected x–y correlation. The outlier illustration and radio upper-limit example are separate from this fit.

**Configure your analysis.** The experiment controls leave your settings unchanged. Select **My fit** to review your configuration, reset it or preview the generated Python. Select a setting in the summary to edit it and choose **Apply to my fit**. Applied choices stay in this tab when the browser permits session storage. Otherwise they last until you leave the page.

**Prepare your CSV and code.** Choose **Open Fit Builder** in **My fit** to set the CSV path, column names and equation. In **Variables and data**, **Suggested CSV header** previews the columns the script reads. It updates when you change error sources, add a correlation column or select a fold column. Use **Apply changes to My fit** to bring compatible edits back. The guide uses preset error columns, fold counts and integration grids. If you customize these in the Builder, copy the script before leaving. Only recognized choices and numbers travel in the link.

## Technical reference

In the guide’s **Code walkthrough**, follow one of the 240 synthetic observations through the current code. Start with observation 23 (DataFrame index 22). Select a dot or enter a row number. Follow **True predictors** to see the weighted distribution of x₃, **Row likelihood** to compare integration settings, and **Parameter updates** to replay the joint MAP fit. The three branches after **Fit result** cover predictions, intervals and model comparison. Use **Read the Python source** in each step for the exact functions and line ranges.

Use **Options & defaults** to search the 35 optional arguments of `af.fit`, all exported functions and classes, public methods, properties and stored attributes. The comparison at the top separates ordinary Python defaults from choices made in the example and the builder. Each step of the walkthrough links to the corresponding filter. Expand an argument for an example or a method for its signature and source.

In **Automatic decisions**, try **Mixed rows** and **One gap**. The first uses a Sobol grid on just one row while retaining tangent mode. The second selects quadrature but can integrate the two intervals analytically. The remaining sections explain name inference, initialization, prior selection, comparison fits, diagnostics and opt-in methods.

## Search and copy

Choose **Search** in the header or press `/` outside a text field. You can also use Ctrl+K or Cmd+K. Search all guides, the changelog and the builder by topic or function name. Use the arrow keys and Enter to open a section, or Esc to close the search. Use **Documentation** to switch chapters and **On this page** to jump to a heading. On smaller screens, open either list above the chapter.

Each Python and shell example has a **Copy code** button. It copies just the code and preserves indentation. If the browser denies clipboard access, the selected code can still be copied manually.

## Try the Fit Builder

1. Start from the notebook example or select **Blank equation**.
2. Enter the right-hand side with explicit multiplication and Python-style powers. Use **+ Predictor** or **+ Coefficient** to accept a suggested name or enter a custom identifier. Click a name in the table to rename all uses without losing its settings.
3. Under **Variables and data**, set error bars for the response and predictors. Changing a variable’s role moves it between the measurements and coefficients. Set predictor limits and coefficient bounds under **Physical limits and bounds**. In **Variables and data**, check the CSV header and set the path relative to the directory where you will run Python.
4. **Copy raw** copies the right-hand side without quotes. **Copy LaTeX** copies the mean equation with the response and equals sign, without math delimiters. **Copy code** copies the Python script. On small screens, select **Python code** to see the script and **Edit fit** to return to the controls.

The generated `af.fit()` call omits settings that match AstraFit’s defaults. It keeps explicit coefficient names and `strict_names=True`. The notebook example includes `integration="quadrature"` because AstraFit normally uses the tangent method. If you specify gaps or a domain rule, AstraFit selects quadrature automatically.

AstraFit reserves `intrinsic_scatter` as a fitted quantity. Use a different name for coefficients. For the notebook preset, save `synthetic_data.csv` in your working directory or set **CSV path** to its location. Use [AstraFit 1.4.2](../README.md#install) for all Builder options. Install the plot extra for residual plots.

If an exact covariate informs a noisy predictor, select **Joint Gaussian · include exact inputs**. Check the population assumption and compare with the default. An externally calibrated mixture can also include every predictor. Use the displayed ordering for all its arrays. Columns omitted from the suggested CSV header are excluded before fitting.

Choose **Adaptive** to resolve narrow peaks or **Normal grid** for a deterministic comparison. Both require one predictor in the population, symmetric errors and no predictor cuts. Exact predictors count when you include them in a joint population. Use **Quadrature** for numerical integration with additional population coordinates, asymmetric errors or predictor cuts.

**Check integration** evaluates the fitted parameters again without changing the estimates. The script prints the rule chosen by `integration="auto"`. For a nonlinear relation with an eligible noisy predictor, the check uses adaptive integration. Otherwise it requests quadrature. Zero samples indicate an analytic calculation. For eligible nonlinear fits the Builder adds a separate normal-grid comparison. Inspect the largest row change as well as the average. Before interpreting curvature or rankings, refit all candidates with a compatible numerical method.

To **refit** a nonlinear tangent or numerical quadrature fit, enter a point cap such as 8192 in **Refit up to this many points**. The script doubles Sobol grids on the training data and returns the refined fit when log scores stabilize. The cap must be a power of two at least twice the initial sample count. Leave it blank for analytic fits or cross-validation. See [refitting on doubled grids](../docs/method.md#refitting-on-doubled-grids).

For a MAP fit select **Joint posterior** under **Uncertainty intervals**. The default blocked sampler adds a separate step for free intrinsic scatter. Choose **Multimodal** to explore separated solutions. Supply optional candidate starts as JSON, for example `[{"a":-1},{"a":1}]`. Compare occupancy and switches across chains. Choose **Mixed** to combine local and independent proposals without a separate scatter move, or **Random walk** for local proposals only. Review the printed diagnostics before using any intervals.

### Choose error sources

Under **Variables and data**, choose the **Error bars** for each measurement. Each variable with error bars gets a row under **Error sources**.

| Source | Example for a variable named `mass` |
|---|---|
| **Default CSV columns** | Read symmetric errors from `mass_std` or asymmetric errors from `mass_std_minus` and `mass_std_plus`. |
| **Custom CSV columns** | Enter the existing header `err_mass` or the two headers `err_mass_lo` and `err_mass_hi`. |
| **Constant** | Use one standard deviation (e.g. `0.3`) or two widths (e.g. `0.2` below and `0.4` above) for every object. No error column is needed for this variable. |

Enter widths in the same units as the measurement. Blank column names keep the displayed defaults. For **Mixed** errors, the script renames custom columns in memory so AstraFit can use the symmetric width on rows with two blank asymmetric widths. Enter two zeros for an exact measurement.

### Correlated measurement errors

Suppose the same calibration affects the measured mass and luminosity of each star. Use the error correlation from that calibration. The correlation of mass and luminosity across the catalogue measures a different relationship.

1. Under **Variables and data**, set the error bars for both measurements to **Symmetric**. Supply positive standard deviations through CSV columns or constants.
2. Under **Correlated measurement errors**, choose **+ Add pair** and select two predictors or a predictor and the response.
3. Choose **Correlation (ρ)** or **Covariance**. Enter a **Constant** for the whole sample or choose **CSV column** for a value per object. For example, a column named `rho_xy` gives `correlations={("x", "y"): "rho_xy"}` in the Python script. Covariance has units of the product of the two variables and equals ρ times the two standard deviations.

AstraFit uses the supplied values in the fit and predictive intervals. Omitted pairs have zero covariance. For **Mixed** errors, use a column with zero wherever either measurement has asymmetric or zero error. The Builder checks constant correlation matrices. AstraFit checks each row when the script runs, including positive definiteness. **My fit** can share a single constant x–y correlation with the Builder. For additional pairs, covariance or custom CSV columns, copy your code from the Builder.

### Restrict the predictor domain

In **Physical limits and bounds**, check the box beside each rule you want to apply. Unchecking a rule keeps its entries visible and removes it from the script. Presets with limits already have **Limits** checked.

To reproduce the three rules in the animation, start with the notebook equation and use data that follow these physical assumptions.

1. Under **Limits**, set the minimum and maximum for each true predictor or fitted coefficient. Leave either end blank for no bound. Keep `x_3` between 0 and 1.
2. Check **Gaps**. In **Excluded intervals**, enter `{"x_3": [[0.4, 0.6]]}`. Both endpoints remain eligible. Put multiple intervals under a single key and use `null` for an unbounded end.
3. Check **Physical domain**. In **Allowed region**, enter `x_2**2 + x_3**2 <= 1`. Check the generated `def allowed(x)` function and `domain=allowed` in the Python preview.

For custom columns, use the predictor names shown in the table. Renaming a predictor updates both fields. Enter one comparison per line. Choose **All comparisons** for AND or **Any comparison** for OR. The resulting region always intersects the limits and exclusions. Use arithmetic, parentheses, numbers and `<`, `<=`, `>` or `>=`. For more complex logic, edit the generated function in Python following the [callback contract](../docs/domains.md#callback-contract).

The Builder selects quadrature when you apply a gap or a physical domain comparison. Uncheck both rules to restore the previous integration setting. Select **Fit diagnostics** and **Check integration** to inspect the fit when you run the script. The Builder checks syntax only. It has no access to your data.

### Choose coefficient starting values

In **Coefficient settings**, leave **Start** blank to let AstraFit choose the initial value. It uses 1 when that lies strictly inside the bounds. Otherwise it uses the midpoint of two finite bounds or a value one unit inside a single bound.

The **Least-squares prefit** is a separate step, enabled by default. It starts from the values you entered or AstraFit’s defaults. If it succeeds, the joint fit starts from the refined values. If it fails or you turn it off, the joint fit starts from the original values. Use **Fixed** to keep a coefficient unchanged throughout the fit.

### Set cross-validation folds

Suppose each galaxy has several observations and you want to predict new galaxies. Assign every observation of a given galaxy the same fold label so that the entire galaxy is held out together. Under **Fit options**, set **Cross-validation** to **Predefined folds (CSV)**. Enter your column name in **Fold column**. For example, `fold` generates `cv=data["fold"]`. Every row needs a label, with at least two distinct labels overall. Each training split needs at least two rows and one detection.

The script reads fold labels as text to keep IDs such as `01` and `1` distinct. For shuffled rows, choose 3, 5 or 10 folds or select **Custom fold count**. Enter a whole number from 2 through the number of observations. Use the same folds for all equations you compare.

### Set the integration grid

Under **Device, optimization &amp; integration**, choose **Quadrature samples** or select **Custom** and enter a **Sample count**. The default is 512. Use a power of two, with at least 2 points for Sobol quadrature and at least 64 for adaptive integration or a normal grid. Larger grids cost more time and memory. Analytic calculations skip the grid.

### Choose a compute device

Open **Device, optimization &amp; integration**. The default CPU setting leaves the device argument out of the script. Choose **NVIDIA CUDA** to add `device="cuda"` for the current GPU. For a specific GPU, enter its zero-based index among the devices visible to PyTorch. For example, entering 0 adds `device="cuda:0"`. CUDA requires a compatible NVIDIA driver and a CUDA-enabled PyTorch installation. The builder does not inspect your hardware. AstraFit checks availability when the script runs and raises an error if the selected device is unavailable.

### Choose a scatter prior

Leave **Fixed intrinsic scatter** empty and choose **MAP**. The default lognormal has median 0.4 in response units and a natural-log SD of 1. Choose **Known quantile** to specify a threshold and its prior probability for lognormal, half-normal, exponential or half-Cauchy scatter. Use information independent of the fitted data. Use a scale appropriate to the scientific problem. The half-Cauchy gives more weight to very small scatter and has a heavy tail. Exact detections that the model can interpolate may make this fit invalid.

Select **Compare scatter priors at the same median** to refit with lognormal SDs 1 and 2, exponential, half-normal and half-Cauchy shapes. Inspect the scatter estimates and warnings together. See the [matched simulations](../docs/scatter-priors.md). Maximum likelihood and fixed scatter omit the scatter prior. Fixing scatter at zero requires positive response errors on every row.

### Review the assumptions behind an estimate

If a search estimated a power such as `x**1.5043` on these data, choose **Refit fractional powers**. The Builder writes a separate coefficient for each fractional power and uses the original value as its start. Verify positive support for each base. Keep independently known powers fixed. To assess performance after discovery, repeat the search inside each training fold.

The script prints fit warnings even with the summary and diagnostics turned off. Compare MAP estimates with the ML solution used for AIC and BIC when available. A large shift calls for a check of the coefficient units, predictor origin and prior scales.

For curved equations with noisy inputs, select **Check integration** and then refit with the suggested method. For exact and noisy inputs together, **Compare noisy-only and joint Gaussian refits** holds quadrature fixed across two population models. Compare the slopes and scatter if both populations are plausible. For skewed readings, check the measurement model and try an externally calibrated mixture.

### Configure a single-equation fit

| Where | Options |
|---|---|
| **Coefficient settings** | Set starting values, fixed values, or normal MAP priors. Fixed coefficients cannot also have starts, bounds or priors. |
| **Predictor population** | Fit a Gaussian with full or diagonal covariance, or enter [fixed mixture](../docs/observation.md) weights, means and covariances as JSON arrays. Verify the displayed order of noisy predictors against the calibration. |
| **Device, optimization &amp; integration** | Choose CPU or NVIDIA CUDA. Set optimizer starts, iteration limit, prefit, comparison scores, random seed and integration grid size. Cross-validation uses its own default seed. |
| **Outliers &amp; response limits** | Specify both an outlier probability in (0, 1) and a width ratio greater than one for robust scatter. The censoring column accepts `detected`, `upper` and `lower`. Limits need symmetric response errors. Each training split needs a detection. |
| **Uncertainty intervals** | Choose a pairs bootstrap or joint posterior sampling. The script prints diagnostics and withholds posterior intervals when convergence checks fail. Predictive intervals simulate new responses at the supplied predictor measurements before censoring. See the [sampling guide](../docs/sampling.md). |
| **Include in the script** | Request summaries, LaTeX, fit statistics, fitted predictions, diagnostics, latent predictor estimates, an integration check and a residual plot. |

The [Fit Builder coverage table](fit-builder-coverage.md) compares all 35 optional fit keywords. For custom prior functions, population reference priors or weighted linear bounds, use the [Python API](../docs/api.md). For PySR imports, parallel comparisons, checkpoints or nested validation, see [Comparing equations](../docs/comparison.md).

## Maintenance

Use Python 3.11 or newer for the website tools, with Beautiful Soup 4, Pandoc and Node.js. Set the `PANDOC` and `NODE` environment variables to the executable paths if needed. From the AstraFit root, install the documentation extra and run the build and checks.

```sh
python -m pip install ".[docs]"
python website/build_docs.py
python website/check_docs.py
```

Update chapter titles and reading order in [reading.py](reading.py). Edit the homepage in `website/home.html` and Fit Builder in `website/builder.html`. The site root opens the homepage. Published links to the explicit `/AstraFit/index.html` still open Fit Builder on the web. Link to `index.html#top` to reach the homepage both online and offline. Edit behavior, expression formatting, search and styles in `website/static/`. The build writes `website/dist/` using the [user guide](../GUIDE.md), all `docs/*.md` pages, the benchmark guide and the changelog when present. It regenerates the search index, rewrites local links and includes examples, citation metadata, the license, and linked benchmark and test files. The builder uses native MathML and the pages can be opened directly from disk.

Edit the chapter order, topic text and links in [learn.html](learn.html). Keep topic IDs stable for bookmarks. Each topic names its experiment with `data-lab`, its walkthrough step with `data-trace` and its automatic decision with `data-rule`. Assign each guide setting to just one topic through `data-fields`. The build groups the technical paragraphs under **AstraFit implementation** and indexes each topic for search.

| Guide source | What to edit |
|---|---|
| [experiments.js](static/experiments.js) | Shared figure layout and controls |
| [measurement.js](static/measurement.js) | Recorded measurements, scatter, outliers, residuals, CSV and Python downloads |
| [limits.js](static/limits.js) | Upper-limit probability and six-object example |
| [topic-examples.js](static/topic-examples.js) | Python examples for the remaining topics |
| [lessons.js](static/lessons.js) | Predictor constraints and numerical methods |
| [inference.js](static/inference.js) | Likelihood, marginalization and prior weighting |
| [results.js](static/results.js) | Parameter uncertainty, predictions, residuals and model comparison |
| [settings.js](static/settings.js) | Topic settings, My fit, tab storage and code preview |
| [guide-config.js](static/guide-config.js) | Shared defaults, validation and URL fields for both Builder views |
| [learn.js](static/learn.js) and [learn.css](static/learn.css) | Chapter navigation, topic display and responsive layout |

Recreate the 2,280 measurement scenarios with `python website/record_lesson.py` using AstraFit’s runtime dependencies. Use `--workers 4` to run four fits at a time. Three baseline fits supply the coefficient covariance and standard errors used in the results chapter. If you add a topic, update the chapter list in [check_docs.py](check_docs.py). The checks cover topic links, guide settings, recorded scenarios, guide URLs and agreement between the preview and the Builder.

Edit walkthrough steps and their `data-source` references in `website/flow.html`. The build extracts the named functions from the local Python files using the standard library AST parser. It does not run the fit. To refresh the walkthrough numbers after changing the example or the algorithm, run `python website/trace_example.py` with AstraFit’s runtime dependencies from the project root. This regenerates `website/static/fit-example.js`. Review the matching explanations, version and checks before rebuilding the site.

The catalog reads Python signatures and defaults from source. Maintain the explanations in `website/fit_notes.py` and `website/api_notes.py`. The build compares the entries with the exports, public methods, properties and stored attributes it finds. When the likelihood logic changes, run `python website/probe_routes.py` from the project root with the runtime dependencies installed. It records 360 combinations of measurement formats, curve shapes, support and integration requests in `website/static/routes.js`. It evaluates four synthetic rows at fixed parameters and records incompatible combinations. The normal documentation build reads those results offline.

The build rewrites guide links in the bundled example notebook for the offline HTML site and preserves the source notebook. The checker validates notebook and site links, anchors, search results and code copies. It runs `check.cjs` with simulated controls and a mock clipboard, then parses the generated Python scripts. It does not execute any generated fits or deploy the site.

For an optional browser check, run `node website/check_layout.cjs` after building. It opens all nine walkthrough steps and the Fit Builder equation editor at phone, tablet and desktop widths. It uses the Playwright Node package and its Chromium browser. Set `CHROMIUM_PATH` to use a local Chrome or Chromium executable.
