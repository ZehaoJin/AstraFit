"""Extract the homepage's single recorded fit from the interactive guide."""

import json
from pathlib import Path


def measurement(here: Path) -> str:
    """Return the default measurement experiment as an inline JSON data block."""
    source = (here / "static" / "lesson-data.js").read_text(encoding="utf8")
    data, _ = json.JSONDecoder().raw_decode(source.partition("const lessonData = ")[2])

    # Match measurementLab's initial controls independently of the recording order.
    settings = dict(sigma=0.9, yScale=0.2, intrinsic=0.35, split=False, varying=False, rho=0)
    (case,) = (c for c in data["measurements"] if settings.items() <= c.items())
    plot = {axis: data["vectors"][case[axis]] for axis in ("x", "y")}
    plot.update({key: case[key] for key in ("sigma", "yScale", "naive", "slope", "intercept")})
    return json.dumps(plot, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
