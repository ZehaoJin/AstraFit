"use strict";

// Shared by the guide and both views of the builder. Only named choices and
// numbers travel in the fragment. File paths, column names and code stay local.
var GuideConfig = (() => {
  const required = {task:"fit", curve:"line", x:"symmetric", y:"symmetric", censored:"no", limit:"none"};
  const fields = {
    estimator:"map", integration:"tangent", population:"full", cv:"",
    starts:"1", maxIter:"600", samples:"512", seed:"42", device:"cpu",
    fixedScatter:"", scatterPrior:"lognormal", scatterMedian:"0.4", scatterLogSD:"1",
    outlierProb:"", outlierRatio:"", uncertainty:"off", intervalKind:"", level:"0.95"
  };
  const checks = {
    summary:"1", stats:"0", diagnostics:"0", predict:"0", latent:"0",
    residualPlot:"0", sensitivity:"0", checkIntegration:"0", latex:"0"
  };
  const defaults = Object.freeze({
    ...required, ...fields, ...checks, rho:"",
    aMin:"", aMax:"", aFixed:"", aInitial:"", aPriorMean:"", aPriorSD:""
  });
  const errors = ["exact","symmetric","split"];
  const choices = {
    task:["fit","predict","compare"], curve:["line","curve"], x:errors, y:errors,
    censored:["no","yes"], limit:["none","positive","fraction"],
    estimator:["map","ml"], integration:["tangent","quadrature"], population:["full","diagonal"],
    cv:["","3","5","10"], samples:["128","256","512","1024","2048"], device:["cpu","cuda"],
    scatterPrior:["lognormal","half_cauchy"], uncertainty:["off","bootstrap","posterior"],
    intervalKind:["","signal","true","measured"]
  };
  const numeric = {
    rho:"the x–y measurement correlation",
    starts:"starting points", maxIter:"iteration limit", seed:"random seed",
    fixedScatter:"fixed scatter", scatterMedian:"scatter prior median", scatterLogSD:"SD of log scatter",
    outlierProb:"outlier probability", outlierRatio:"outlier width ratio", level:"interval level",
    aMin:"the minimum of a", aMax:"the maximum of a", aFixed:"fixed a",
    aInitial:"the starting value of a", aPriorMean:"the prior mean of a", aPriorSD:"the prior SD of a"
  };
  const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

  // Older links have just six keys. Keep their implied settings unless a
  // reader explicitly changes them, including turning off CV or predictions.
  function implied(s) {
    return {...defaults,
      integration:s.curve === "curve" && s.x !== "exact" ? "quadrature" : "tangent",
      cv:s.task === "compare" ? "5" : "",
      predict:s.task === "predict" ? "1" : "0"
    };
  }

  function validate(state) {
    if (!state || typeof state !== "object" || Array.isArray(state) ||
        Object.keys(required).some(k => !Object.hasOwn(state,k)))
      return "Choose a goal, equation, measurement errors and limits.";
    for (const [key,value] of Object.entries(state)) {
      if (!Object.hasOwn(defaults,key) || typeof value !== "string")
        return "The guide contains an unrecognized setting.";
    }
    const s = {...implied(state), ...state};
    for (const [key,allowed] of Object.entries(choices)) {
      if (!allowed.includes(s[key])) return "Choose a supported value for " + key + ".";
    }
    if (Object.keys(checks).some(k => s[k] !== "0" && s[k] !== "1"))
      return "Choose whether to include each output.";
    for (const [key,label] of Object.entries(numeric)) {
      if (s[key] === "" && defaults[key] === "") continue;
      if (!decimal.test(s[key]) || !Number.isFinite(Number(s[key])))
        return "Enter a finite number for " + label + ".";
    }
    if (s.rho !== "" && (s.x !== "symmetric" || s.y !== "symmetric" || Math.abs(Number(s.rho)) >= 1))
      return "Use symmetric errors in x and y and a correlation strictly between −1 and 1.";
    for (const key of ["starts","maxIter","seed"]) {
      const n = Number(s[key]), min = key === "seed" ? 0 : 1;
      if (!Number.isSafeInteger(n) || n < min)
        return "Enter a whole number of at least " + min + " for " + numeric[key] + ".";
    }
    if (s.censored === "yes" && s.y === "split")
      return "Rows with response limits need symmetric errors or exact thresholds.";
    if (s.fixedScatter && Number(s.fixedScatter) < 0) return "Fixed scatter must be zero or greater.";
    const zeroScatter = s.fixedScatter !== "" && Number(s.fixedScatter) === 0;
    if (zeroScatter && s.y === "exact") return "Zero intrinsic scatter requires positive errors in y.";
    if (s.outlierProb || s.outlierRatio) {
      if (!(Number(s.outlierProb) > 0 && Number(s.outlierProb) < 1 && Number(s.outlierRatio) > 1))
        return "Set the outlier probability between 0 and 1 and the width ratio above 1.";
      if (zeroScatter) return "Outlier modeling requires positive intrinsic scatter.";
    }
    if (Number(s.scatterMedian) <= 0 || Number(s.scatterLogSD) <= 0)
      return "Use positive values for the scatter prior median and log standard deviation.";
    if (s.sensitivity === "1" && (s.fixedScatter || s.estimator !== "map"))
      return "To compare scatter priors, use MAP and let AstraFit estimate the scatter.";
    if (s.aFixed && (s.aMin || s.aMax || s.aInitial || s.aPriorMean || s.aPriorSD))
      return "Clear the bounds, start and prior for a before fixing its value.";
    if (s.aMin && s.aMax && Number(s.aMin) >= Number(s.aMax))
      return "The minimum for a must be below its maximum.";
    if (s.aInitial && ((s.aMin && Number(s.aInitial) < Number(s.aMin)) ||
                       (s.aMax && Number(s.aInitial) > Number(s.aMax))))
      return "Choose a starting value for a within its bounds.";
    if (s.aPriorSD && Number(s.aPriorSD) <= 0) return "The prior SD for a must be positive.";
    if (s.estimator !== "map" && (s.aPriorMean || s.aPriorSD))
      return "Use MAP to set a coefficient prior.";
    if (s.uncertainty === "posterior" && s.estimator !== "map")
      return "Joint posterior sampling requires MAP.";
    if (s.uncertainty === "off" && s.intervalKind)
      return "Choose bootstrap or joint posterior sampling for predictive intervals.";
    if (!(Number(s.level) > 0 && Number(s.level) < 1))
      return "Set the interval level between 0 and 1, for example 0.95.";
    return "";
  }

  function url(state, view = "guided") {
    if (validate(state) || !["guided","preview"].includes(view)) return "";
    const base = implied(state), params = new URLSearchParams();
    for (const key of Object.keys(defaults)) {
      if (Object.hasOwn(required,key) || (Object.hasOwn(state,key) && state[key] !== base[key]))
        params.set(key,state[key]);
    }
    return "builder.html#" + view + "?" + params;
  }

  function read(hash) {
    if (!/^#(?:guided|preview)(?:\?|$)/.test(hash)) return undefined;
    const query = hash.slice(hash.indexOf("?") + 1);
    if (query.split("&").some(pair => !pair.includes("="))) return null;
    const params = new URLSearchParams(query), state = Object.fromEntries(params);
    if (Object.keys(state).length !== [...params].length || validate(state)) return null;
    return {...implied(state), ...state};
  }

  return Object.freeze({defaults, validate, url, read,
    fields:Object.freeze(Object.keys(fields)), checks:Object.freeze(Object.keys(checks))});
})();
if (typeof module !== "undefined") module.exports = GuideConfig;
