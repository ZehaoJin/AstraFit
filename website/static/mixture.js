"use strict";

// The script receives only checked arrays, never raw textarea contents.
function mixtureCode(names) {
  const d = names.length;
  el("mixtureNames").textContent = names.join(", ") || "None";
  el("mixtureWeights").placeholder = "[0.4, 0.6]";
  el("mixtureMeans").placeholder = d === 1 ? "[[-1], [1]]"
    : d === 2 ? "[[-1, 0], [1, 0.5]]" : "One vector per component";
  el("mixtureCovs").placeholder = d === 1 ? "[[[0.25]], [[0.16]]]"
    : d === 2 ? "[[[1, 0.2], [0.2, 1]], [[1, 0], [0, 0.5]]]" : "One square matrix per component";
  if (!d) throw Error("Assign a measurement error to at least one predictor for a Gaussian mixture.");
  if (new Set(names).size !== d || !names.every(n => typeof n === "string" && /^[A-Za-z][A-Za-z0-9_]*$/.test(n)))
    throw Error("Use distinct predictor names for the mixture.");

  function read(id, label) {
    let data;
    try { data = JSON.parse(val(id)); } catch { /* Show the field name below. */ }
    if (!Array.isArray(data) || !data.length)
      throw Error("Enter mixture "+label+" as a nonempty JSON array.");
    return data;
  }

  const weights = read("mixtureWeights", "weights");
  const k = weights.length;
  if (!weights.every(w => Number.isFinite(w) && w > 0) ||
      Math.abs(weights.reduce((a, b) => a + b, 0) - 1) > 1e-8 + 1e-5)
    throw Error("Mixture weights must be positive finite numbers and sum to one.");

  const vector = row => Array.isArray(row) && row.length === d && row.every(Number.isFinite);
  const means = read("mixtureMeans", "means");
  if (means.length !== k || !means.every(vector))
    throw Error("Mixture means must have shape ("+k+", "+d+") with finite numbers.");
  const covariances = read("mixtureCovs", "covariances");
  if (covariances.length !== k || !covariances.every(m => Array.isArray(m) && m.length === d && m.every(vector)))
    throw Error("Mixture covariances must have shape ("+k+", "+d+", "+d+") with finite numbers.");

  covariances.forEach((matrix, index) => checkPositiveDefinite(matrix, "Mixture covariance "+(index + 1)));

  const literal = a => JSON.stringify(a).replaceAll(",", ", ");
  return [
    "af.GaussianMixture(",
    "        names="+literal(names)+",",
    "        weights="+literal(weights)+",",
    "        means="+literal(means)+",",
    "        covariances="+literal(covariances)+",",
    "    )"
  ].join("\n");
}

// Match the Python symmetry tolerance, then check for positive LDLᵀ pivots.
// Measurement correlations also have a lower limit on the smallest eigenvalue.
function checkPositiveDefinite(matrix, label, floor=0) {
    const d = matrix.length;
    const factor = matrix.map(() => []);
    for (let i = 0; i < d; i++) {
      for (let j = 0; j <= i; j++) {
        const a = matrix[i][j], b = matrix[j][i];
        if (Math.abs(a - b) > 1e-14 + 1e-12 * Math.min(Math.abs(a), Math.abs(b)))
          throw Error(label+" must be symmetric.");
        let value = (a + b) / 2 - (i===j ? floor : 0);
        for (let h = 0; h < j; h++) value -= factor[i][h] * factor[h][h] * factor[j][h];
        factor[i][j] = i === j ? value : value / factor[j][j];
        if (!Number.isFinite(factor[i][j]) || (i === j && value <= 0))
          throw Error(label+" must be positive definite.");
      }
    }
}
