"""Generate packaging/PYPI.md from README.md without network access.

Run with --render to refresh the equation images using Matplotlib 3.10.0.
Ordinary updates and --check require only the Python standard library.
"""

import argparse
from hashlib import sha256
import html
from math import ceil
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets/pypi"
DESCRIPTION = ROOT / "packaging/PYPI.md"
RECEIPT = ROOT / "packaging/equations.sha256"
GH = "https://github.com/ZehaoJin/AstraFit"
RAW = "https://raw.githubusercontent.com/ZehaoJin/AstraFit/main/"
SITE = "https://zehaojin.github.io/AstraFit/"
PAGES = {
    "docs/method.md": "method.html", "docs/api.md": "api.html",
    "benchmarks/README.md": "benchmarks.html", "CHANGELOG.md": "changelog.html",
    "examples/synthetic_data.csv": "examples/synthetic_data.csv",
}
INLINE = {
    "$(x)$": "(𝑥)", "$(y)$": "(𝑦)", "$(a, b, c, d)$": "(𝑎, 𝑏, 𝑐, 𝑑)",
    r"$\sigma_{\mathrm{int}}$": "σ<sub>int</sub>", r"$(\epsilon)$": "(ϵ)",
}
ALT = {
    "model": "y_true = (a + b x₁) exp(−c x₂²) + d x₃ + ε, where ε is normally distributed with mean zero and standard deviation σ_int.",
    "fit": "y = (1.61795 ± 0.0485919) x₃ + ((1.50158 ± 0.0343055) + (0.962305 ± 0.0354486) x₁) exp(−(0.842388 ± 0.0366079) x₂²)",
    "truth": "μ_y = 1.6 x₃ + (1.5 + x₁) exp(−0.8 x₂²).",
}
SCALE = 3
DPI = 96 * SCALE
PAD = 5
FONT_PT = 17
COLOR = "#192736"


def equations(displays):
    model, fitted, truth = displays
    yield "model", [(0, " ".join(model.splitlines()))]

    # MathText does not implement the aligned environment. Unwrap this
    # expression, then break before the exponential to keep the errors legible.
    if not (fitted.startswith(r"\begin{aligned}") and fitted.endswith(r"\end{aligned}")):
        raise ValueError("Review the updated fit layout in README.md")
    line1, line2 = fitted.removeprefix(r"\begin{aligned}").removesuffix(
        r"\end{aligned}"
    ).strip().split(r"\\")
    line1 = line1.strip().replace("&=", "=")
    line2 = line2.strip().removeprefix(r"&\quad").strip()
    factor, exponent = line2.split(" e^")
    yield "fit", [(0, line1), (30, factor), (54, r"\times\;e^" + exponent)]
    yield "truth", [(0, truth)]


def typeset(path: Path, lines):
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties

    with mpl.rc_context({"text.usetex": False, "text.hinting": "none", "mathtext.fontset": "cm"}):
        fig = Figure(figsize=(2, 1), dpi=DPI, facecolor="none")
        canvas = FigureCanvasAgg(fig)
        renderer = canvas.get_renderer()
        font = FontProperties(size=FONT_PT, math_fontfamily="cm")
        rows = []
        y = PAD * SCALE
        width = 0
        for indent, tex in lines:
            label = "$" + tex + "$"
            w, h, depth = renderer.get_text_width_height_descent(label, font, ismath=True)
            x = (PAD + indent) * SCALE
            rows.append((x, y + h - depth, label))
            width = max(width, x + w)
            y += h + 6 * SCALE
        css_w = ceil(width / SCALE) + PAD
        css_h = ceil(y / SCALE) - 6 + PAD
        if css_w > 575:
            raise ValueError(f"Reflow {path.name} to fit the description column")
        fig.set_size_inches(css_w / 96, css_h / 96)
        for x, baseline, label in rows:
            fig.text(x / (css_w * SCALE), 1 - baseline / (css_h * SCALE), label,
                     fontproperties=font, color=COLOR, va="baseline", ha="left")
        canvas.print_png(path, metadata={"Software": "AstraFit"})
        print(f"{path.name} width={css_w} height={css_h} @ {SCALE}x")


def rewrite(ref):
    url = urlsplit(ref)
    if url.scheme or url.netloc or not url.path:
        return ref
    if url.path == "website/README.md":
        return SITE + {"interactive-guide": "flow.html", "try-the-fit-builder": "index.html"}[url.fragment]
    if url.path.startswith("docs/assets/"):
        return RAW + ref
    if url.path in PAGES:
        return SITE + PAGES[url.path] + (("#" + url.fragment) if url.fragment else "")
    return GH + "/blob/main/" + ref


def description(source, images):
    md = source

    def replace(old, new):
        nonlocal md
        if md.count(old) != 1:
            raise ValueError(f"Expected a single {old!r} in the README. Review the PyPI rules.")
        md = md.replace(old, new)

    # PyPI prefixes fragment links but leaves manually supplied IDs alone.
    replace('<a id="top" name="top"></a>', '<a id="user-content-top"></a>')
    for label in ('Documentation website', 'Quick start', 'AI agent skill'):
        replace(f'>{label}<', '>' + label.replace(' ', '&nbsp;') + '<')
    md, n = re.subn(r'<picture>\s*<source [^>]*>\s*(<img [^>]+>)\s*</picture>', r'\1', md)
    if n != 1:
        raise ValueError("Review the README header and video markup")
    # Keep a single absolute URL in the copyable example.
    replace('From the root of a source checkout, use Python 3.10 or newer.', 'Use Python 3.10 or newer.')
    replace('python -m pip install .\n', 'python -m pip install astrafit\n')
    replace('data = pd.read_csv("examples/synthetic_data.csv")',
            'data = pd.read_csv(\n    "' + SITE + '"\n    "examples/synthetic_data.csv"\n)')
    replace('install it from the repository root with the', 'install it with the')
    replace('npx skills add ./skills/astrafit', 'npx skills add ZehaoJin/AstraFit --skill astrafit')
    banner = ('<p align="center">\n  <a href="' + SITE + 'guide.html#walkthrough">\n'
              '    <img src="docs/assets/readme/watch.svg" width="800" '
              'alt="Play the 40-second AstraFit walkthrough on the documentation website">\n'
              '  </a>\n</p>')
    md, n = re.subn(r'(?m)^https://github\.com/user-attachments/assets/[0-9a-f-]{36}$', banner, md)
    if n != 1:
        raise ValueError("Review the README header and video markup")
    for old, new in INLINE.items():
        replace(old, new)
    for tex, name, width in images:
        replace("$$\n" + tex + "\n$$", (
            '<p align="center">\n'
            f'  <img src="docs/assets/pypi/{name}.png" width="{width}" alt="{html.escape(ALT[name])}">\n'
            '</p>'
        ))
    md = re.sub(r'((?:href|src)=")([^"]+)"', lambda m: m[1] + rewrite(m[2]) + '"', md)
    md = re.sub(r'(\]\()([^()\s]+)\)', lambda m: m[1] + rewrite(m[2]) + ')', md)
    if 'github.com/user-attachments/' in md or '$' in md:
        raise ValueError("Review unconverted video or math in the PyPI description")
    return md


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Fail on stale files without writing")
    mode.add_argument("--render", action="store_true", help="Rebuild the equation images too")
    args = parser.parse_args()
    source = (ROOT / "README.md").read_text(encoding="utf-8")
    displays = re.findall(r"(?ms)^\$\$\n(.+?)\n\$\$$", source)
    if args.render:
        ASSETS.mkdir(parents=True, exist_ok=True)

    # Pair each equation with its PNG so checks need no font or graphics stack.
    images, hashes = [], []
    for tex, (name, lines) in zip(displays, equations(displays), strict=True):
        path = ASSETS / f"{name}.png"
        if args.render:
            typeset(path, lines)
        if not path.exists():
            raise SystemExit(f"Missing {path.name}. Run python packaging/make_pypi.py --render")
        png = path.read_bytes()
        digest = sha256(tex.encode("utf-8") + b"\0" + png).hexdigest()
        hashes.append(f"{digest}  {name}\n")
        width = int.from_bytes(png[16:20], "big") // SCALE
        images.append((tex, name, width))
    md = description(source, images)
    receipt = "".join(hashes)
    if args.render:
        RECEIPT.write_text(receipt, encoding="ascii", newline="\n")
    elif not RECEIPT.exists() or RECEIPT.read_text(encoding="ascii") != receipt:
        raise SystemExit("Review the equation alt text and run python packaging/make_pypi.py --render")
    if args.check:
        if not DESCRIPTION.exists() or DESCRIPTION.read_text(encoding="utf-8") != md:
            raise SystemExit("Run python packaging/make_pypi.py to refresh packaging/PYPI.md")
    else:
        DESCRIPTION.write_text(md, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
