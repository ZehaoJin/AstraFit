"use strict";

// Each example uses import astrafit as af and a pandas DataFrame named data.
// These are fixed examples. Moving a chart control never edits the Python.
function addTopicExample(page) {
  const examples={
    population: {
      title:"Fit a fraction between 0 and 1",
      note:'Use columns <code>x</code>, <code>x_std</code> and <code>y</code>. Keep the measured fraction in <code>x</code>, even if it exceeds 1. The <a href="options.html#fit-constraints">constraint</a> applies to the underlying fraction. Compare the first five readings with their inferred means.',
      code:`fit = af.fit("a*x+b", data, constraints={"x": (0, 1)})
print(data[["x"]].assign(inferred_x=fit.latent_means["x"]).head())`
    },
    score: {
      title:"Inspect the contribution of one object",
      note:'For a line fitted to <code>x</code> and <code>y</code> with independent errors, <a href="options.html#fields-fitresult-log-likelihoods">conditional</a> gives the log density of each observed y given its measured x. These values use the fitted parameters. Their sum is the conditional log likelihood.',
      code:`fit = af.fit("a*x+b", data)
log_p = fit.log_likelihoods["conditional"]
print(log_p.iloc[35])  # Object 36 in the example
print(log_p.sum())`
    },
    estimation: {
      title:"Compare the same four objects with and without a prior",
      note:'Use the exact-x sample with a y error of 0.20. The intercept and scatter are known in this simulation. The <a href="options.html#fit-priors">normal prior</a> on slope a has mean 1.35 and standard deviation 0.20.',
      code:`sample = data.head(4)
ml = af.fit("a*x+1", sample, fixed_scatter=0.35, estimator="ml")
map_fit = af.fit("a*x+1", sample, fixed_scatter=0.35,
                 estimator="map", priors={"a": (1.35, 0.20)})
print(ml.coefficients["a"], map_fit.coefficients["a"])`
    },
    integrate: {
      title:"Check the approximation before refitting",
      note:'Use a sample with uncertain x and a curved relation. The <a href="options.html#api-fitresult-check-integration">integration check</a> holds the fitted parameters fixed. The second fit lets the curvature c change.',
      code:`equation = "1 + x + c*x**2"
linearized = af.fit(equation, data)
checks = linearized.check_integration(integration="auto")
print(checks.attrs["integration"], checks[["seed", "max_abs_delta_mean"]])
direct = af.fit(equation, data, integration=checks.attrs["integration"])
print(linearized.coefficients["c"], direct.coefficients["c"])`
    },
    "read-fit": {
      title:"Read each estimate alongside its standard error",
      note:'In the <a href="api.html#results">fit results</a>, slope a and intercept b are coefficients. The intrinsic scatter has its own estimate and standard error in the units of y.',
      code:`fit = af.fit("a*x+b", data)
print(fit.converged, fit.diagnostics["warnings"])
print(fit.coefficients["a"], fit.parameter_errors["a"])
print(fit.intrinsic_scatter, fit.scatter_error)`
    },
    predictions: {
      title:"Calculate three intervals at x = 1",
      note:'For the exact-x sample, use <a href="sampling.html#draw-summaries-and-predictions">posterior draws</a> to include parameter uncertainty. The intervals can differ from the Gaussian approximation above. Check the chain diagnostics before reporting them.',
      code:`fit = af.fit("a*x+b", data)
draws = fit.sample_posterior(draws=2000, chains=4)
print(draws.diagnostics)
if draws.diagnostics["converged"]:
    for target in ("signal", "true", "measured"):
        interval = draws.predictive_interval(
            {"x": [1.0]}, errors={"y": 0.20}, kind=target, level=0.95
        )
        print(target, interval)`
    },
    check: {
      title:"Rank both equations on the same folds",
      note:'Load the <a href="examples/synthetic_data.csv" download>240-object CSV</a> as <code>data</code>. Inspect failures before reading the <a href="api.html#search-archives-ranking-and-validation">ranking</a>. A lower held-out RMSE means smaller prediction errors in y units.',
      code:`models = af.EquationLibrary({
    "exponential": "(a + b*x_1) * exp(-c*x_2**2) + d*x_3",
    "quadratic": "a + b*x_1 - c*x_2**2 + d*x_3",
})
fits = models.fit(data, integration="quadrature",
                  constraints={"x_3": (0, 1)}, bounds={"c": (0, None)})
fits.cross_validate(folds=3)
print(fits.failures, fits.cv_failures)
ranking = fits.rank("cv_rmse")
print(ranking[["id", "cv_rmse", "cv_nll", "bic", "score_basis"]])
print(ranking[["id", "n_omitted", "warnings"]].to_string())`
    }
  };
  const example=examples[page.id];
  if (!example) return;
  const box=document.createElement("div");
  box.className="topic-example";
  box.innerHTML=`<h3>${example.title}</h3><p>${example.note}</p>
    <div class="snippet"><pre tabindex="0"><code></code></pre></div>`;
  const exact=["estimation","predictions"].includes(page.id);
  const load=page.id==="check"?'synthetic_data.csv':'data.csv';
  if(exact||page.id==="score"||page.id==="read-fit"){
    const c=lessonData.measurements.find(c=>c.sigma===(exact?0:.9)&&c.yScale===.2&&
      c.intrinsic===.35&&!c.rho&&!c.split&&!c.varying);
    const link=document.createElement("a");
    link.href=guideMeasurements(c).href;
    link.download=load;
    link.textContent="Download the example CSV";
    box.querySelector("p").append(" ",link);
  }
  if(page.id==="integrate"||page.id==="population"){
    box.querySelector("p").append(" Supply your own data.csv for this example.");
  }
  guidePlots.python(box.querySelector("pre code"),
    'import pandas as pd\nimport astrafit as af\n\ndata = pd.read_csv("'+load+'")\n'+example.code);
  page.append(box);
}
