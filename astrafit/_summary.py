"""Plain text and notebook representations of a fitted model."""

from html import escape
import re

from .inference import SCATTER


_METRICS = {
    "rmse": "RMSE",
    "nll": "Mean negative log likelihood",
    "aic": "AIC",
    "bic": "BIC",
    "log_evidence": "Log evidence",
    "cv_nll": "Cross-validation NLL",
}


class _Summary(str):
    """A printable string with an HTML snapshot for notebook frontends."""

    _html: str

    def _repr_html_(self):
        return self._html

    def _repr_pretty_(self, printer, cycle):
        # IPython's text fallback should preserve line breaks without quoting them.
        printer.text(str(self))


def _table(headers, rows):
    def cells(tag, values):
        parts = []
        for index, value in enumerate(values):
            align = "right" if index else "left"
            if index and value == "nan":
                value = "Unavailable"
            parts.append(f'<{tag} style="text-align:{align}">{escape(value)}</{tag}>')
        return "".join(parts)

    body = "".join(f'<tr>{cells("td", row)}</tr>' for row in rows)
    return (
        '<table class="dataframe" style="flex:1 1 auto;margin:0;font-variant-numeric:tabular-nums">'
        f'<thead><tr>{cells("th", headers)}</tr></thead><tbody>{body}</tbody></table>'
    )


def format_summary(result):
    """Snapshot the displayed values without retaining the fit or training data."""
    equation = f"{result.model.target} = {result.fitted_equation}"
    count = f"{result.stats['n']} observations"
    parameters = []
    for name, value in {**result.coefficients, SCATTER: result.intrinsic_scatter}.items():
        error = f"{result.standard_errors[name]:.6g}" if name in result.standard_errors else "fixed"
        parameters.append((name, f"{value:.6g}", error))
    metrics = {k: f"{result.stats[k]:.6g}" for k in _METRICS if k in result.stats}
    warnings = result.diagnostics["warnings"]

    lines = [
        f"AstraFit {result.estimator.upper()} | {equation}",
        f"{count}  |  converged = {result.converged}",
        "Parameter                   Estimate     Local SE",
    ]
    lines.extend(f"{name:25} {value:>11}  {error:>11}" for name, value, error in parameters)
    lines.append("   ".join(f"{key} = {value}" for key, value in metrics.items()))
    lines.extend(f"Warning: {s}" for s in warnings)
    summary = _Summary("\n".join(lines))

    # Shorten only decimal literals in the displayed expression, never variable names.
    expression = re.sub(
        r"\b\d+\.\d+(?:[eE][+-]?\d+)?\b",
        lambda match: f"{float(match[0]):.6g}",
        result.fitted_equation,
    )
    estimator = (
        "Maximum a posteriori (MAP)" if result.estimator == "map" else "Maximum likelihood (ML)"
    )
    status = "Converged" if result.converged else "Did not converge"
    accent = "#13847e" if result.converged else "#c36320"
    param_table = _table(
        ("Parameter", "Estimate", "Local standard error"),
        (("Intrinsic scatter" if k == SCATTER else k, v, e) for k, v, e in parameters),
    )
    stats_table = _table(("Fit statistic", "Value"), ((_METRICS[k], v) for k, v in metrics.items()))
    alerts = "".join(f"<div><strong>Warning:</strong> {escape(w)}</div>" for w in warnings)
    summary._html = (
        '<div style="max-width:62em;line-height:1.5">'
        f'<div style="border-left:4px solid {accent};padding-left:0.7em">'
        f"<strong>AstraFit</strong> · {estimator} · {escape(count)} · <strong>{status}</strong>"
        "</div>"
        '<div style="margin:0.7em 0;overflow-wrap:anywhere">'
        f'<code style="white-space:normal" title="{escape(equation)}">'
        f"{escape(str(result.model.target))} ≈ {escape(expression)}</code></div>"
        '<div style="display:flex;flex-wrap:wrap;gap:1em;align-items:flex-start;margin-bottom:0.6em">'
        f"{param_table}{stats_table}</div>{alerts}</div>"
    )
    return summary
