"use strict";

// The selected path comes from a Python probe, including rejected combinations.
function explainRoute(key, route) {
  const [x, y, curve, support, request] = key.split("|");
  const region = support === "domain" || support === "gap";
  const steps = [];
  function step(title, detail) { steps.push({title, detail}); }
  if (route.error) {
    step("AstraFit rejects this combination", route.error);
    step("How to proceed", "Omit the integration argument or select quadrature. A local tangent could connect separate regions through a singularity. An explicit tangent request is rejected before the likelihood runs.");
    return steps;
  }

  const implicit = request === "omitted";
  const resolution = !implicit ? "You supplied the integration setting explicitly." :
    region ? "A nonempty exclusion or a domain callback selects quadrature when you omit integration." :
    "With no gap or domain callback, omitting integration selects tangent mode. Linear bounds alone leave this default unchanged.";
  step((implicit ? "Automatic" : "Requested") + " · " + route.mode, resolution);

  if (route.equation === "exact") {
    step("No latent predictors", "All predictor widths are zero. AstraFit checks the true-value restrictions against the supplied values and skips the predictor population.");
    step("Evaluate the equation directly", "Each row has a single input. Only the response calculation remains. No Sobol grid is needed, even in quadrature mode.");
  } else {
    const equation = {
      tangent: ["Local linear approximation", "The equation is nonlinear in noisy x. AstraFit expands it at a reference point for each row, then uses the resulting slope and intercept."],
      affine: ["Exact affine representation", "The equation is linear plus a constant in the uncertain inputs. Its tangent represents the entire function exactly."],
      direct: ["Original equation at each point", curve === "affine" ?
        "The restricted region needs a grid. Quadrature evaluates the affine equation directly on its supported points." :
        "Quadrature evaluates the nonlinear curve at plausible true predictor values and averages response densities using their weights."],
    };
    step(...equation[route.equation]);
    const causes = [];
    if (route.fixed) causes.push("The Boolean domain fixes the proposal and mask, then reweights the supported points as the population changes.");
    if (support === "two") causes.push("Two active bound directions require numerical integration.");
    if (curve === "nonlinear" && route.mode === "quadrature") causes.push("Direct integration of this nonlinear function needs a grid.");
    if (x === "split" || x === "mixed") causes.push(x === "mixed" ?
      "One row has an asymmetric predictor error." : "All rows have asymmetric predictor errors.");
    if (support !== "none" && y !== "gaussian") causes.push(y === "limit" ?
      "The upper limit and the physical cut require a grid on the first row." :
      "A physical cut combined with split response errors requires a grid.");
    if (route.grid === "none") {
      step("No Sobol grid", support === "gap" ?
        "AstraFit sums Gaussian probabilities across the two allowed intervals analytically. Quadrature mode can therefore use zero samples." :
        support === "one" ? "A single bound can use Gaussian interval probabilities for this combination of errors." :
        "Symmetric predictor errors allow a Gaussian update. The response can be integrated analytically even with split errors or an upper limit here.");
    } else if (route.grid === "some") {
      step("Sobol grid · 1 of 4 rows", causes.join(" ") + " The engine separates the numerical row from three analytic rows, then restores the input order.");
    } else {
      if (support === "gap") causes.push("The gap creates two strata. A grid needed by any row applies to the whole batch for this region.");
      step("Sobol grid · all 4 rows", causes.join(" "));
    }
  }
  const response = {
    gaussian: "Combine intrinsic scatter and symmetric response noise in the Gaussian likelihood.",
    split: "Integrate the two halves of the split-normal measurement error against Gaussian scatter.",
    limit: "Use the probability of falling below the upper limit for row one and detection densities for the other three.",
  };
  step("Score the response", response[y]);
  return steps;
}

function setupDecisions() {
  const controls = [...document.querySelectorAll(".scenario select")];
  const buttons = [...document.querySelectorAll("[data-case]")];
  const path = document.getElementById("decision-path");
  function update() {
    const key = controls.map(control => control.value).join("|");
    const route = fitRoutes.routes[key];
    const grid = {none: "No grid", some: "Grid on one row", all: "Grid on every row"};
    document.querySelector(".mobile-outcome").textContent =
      (route.error ? "Conflicting settings" : route.mode + " · " + grid[route.grid]) + " ↓";
    buttons.forEach(button => button.setAttribute("aria-pressed", button.dataset.case === key));
    const list = document.createElement("ol");
    for (const {title, detail} of explainRoute(key, route)) {
      const li = document.createElement("li");
      const h = document.createElement("h3");
      h.textContent = title;
      const p = document.createElement("p");
      p.textContent = detail;
      li.append(h, p);
      list.append(li);
    }
    path.classList.toggle("conflict", !!route.error);
    path.replaceChildren(list);
    if (route.error) {
      const reset = document.createElement("button");
      reset.type = "button";
      reset.textContent = "Let AstraFit choose";
      reset.onclick = () => {
        const request = document.getElementById("case-request");
        request.value = "omitted";
        update();
        request.focus({preventScroll:true});
      };
      path.append(reset);
    } else {
      const note = document.createElement("p");
      note.className = "grid-note";
      note.textContent = route.grid === "none" ?
        "integration_samples = 0  ·  The samples setting is unused here." :
        "integration_samples = 512  ·  Default seed 42" + (route.strata > 1 ? " · 512 points per stratum" : "");
      path.append(note);
    }
  }
  controls.forEach(control => control.addEventListener("change", update));
  buttons.forEach(button => button.addEventListener("click", () => {
    button.dataset.case.split("|").forEach((v, i) => controls[i].value = v);
    update();
  }));
  update();
}

if (typeof document !== "undefined") setupDecisions();
if (typeof module !== "undefined") module.exports = {explainRoute};
