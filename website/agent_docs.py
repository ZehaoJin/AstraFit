"""Generate agent resources from the same Markdown used by the static site."""

from html import escape
import json
from pathlib import Path
import re
import tomllib
from urllib.parse import urljoin, urlsplit

SITE = "https://zehaojin.github.io/AstraFit/"
AGENTS = SITE + "for-agents/"
REPO = "https://github.com/ZehaoJin/AstraFit"
SUMMARY = (
    "AstraFit is a Python package for errors-in-variables regression. "
    "Fit linear or nonlinear equations to one continuous response and one or more "
    "predictors, with measurement errors on both sides and intrinsic scatter."
)
# Keep links and task descriptions consistent across HTML, JSON and the short index.
TASKS = [
    ("Fit an equation with error bars on both axes", "af.fit", "guide.html#your-first-fit"),
    ("Specify asymmetric errors or correlations", "errors, correlations", "api.html#inputs"),
    ("Handle upper or lower limits on the response", "censoring", "observation.html#limits-on-measured-responses"),
    ("Restrict true predictor values", "constraints, exclude, domain", "domains.html#physical-support-for-true-predictors"),
    ("Compare equations or refit PySR candidates", "af.EquationLibrary", "comparison.html"),
    ("Estimate uncertainty by bootstrap or posterior sampling", "FitResult", "sampling.html"),
]


def _markdown(lib, source, pages):
    """Resolve relative links before combining chapters. Keep code examples intact."""
    text = (lib / source).read_text(encoding="utf8")
    if source == "GUIDE.md":
        text = re.sub(r'^\s*<p align="center">.*?</p>\s*', "", text, flags=re.S)
        text = re.sub(r"^### Contents\s+.*?(?=^## )", "", text, flags=re.M | re.S)
        text = "# User guide\n\n" + text.replace("[Back to contents](#contents)", "")
        text = re.sub(r"<summary>(.*?)</summary>", r"### \1", text)
        text = text.replace("<details>", "").replace("</details>", "")

    def absolute(match):
        url = urlsplit(urljoin(source, match[1]))
        if url.scheme or url.netloc:
            return match[0]
        path = pages.get(url.path, url.path)
        return "](" + urljoin(SITE, url._replace(path=path).geturl()) + ")"

    chunks = text.split("```")
    for i in range(0, len(chunks), 2):
        chunks[i] = re.sub(r"\]\(([^\s)]+)\)", absolute, chunks[i])
    return "```".join(chunks).strip() + "\n"


def generate_agent_docs(lib: Path, out: Path) -> str:
    """Write text resources and return the guide body for the shared site shell."""
    project = tomllib.loads((lib / "pyproject.toml").read_text(encoding="utf8"))["project"]
    version = project["version"]
    python = project["requires-python"]
    folder = out / "for-agents"
    folder.mkdir(parents=True, exist_ok=True)
    skill = (lib / "skills/astrafit/SKILL.md").read_text(encoding="utf8")
    (folder / "SKILL.md").write_text(skill, encoding="utf8", newline="\n")
    skill_body = skill.split("\n---\n", 1)[1].strip()
    # The first Python example in the skill doubles as the runnable installation check.
    check = skill_body.split("## Check an installation\n", 1)[1].split("\n## ", 1)[0]
    _, example, expected = check.split("```")
    example = example.removeprefix("python\n").strip()
    compile(example, "AstraFit installation check", "exec")

    chapters = ["GUIDE.md", "docs/api.md", "docs/observation.md", "docs/domains.md",
                "docs/method.md", "docs/adaptive.md", "docs/scatter-priors.md",
                "docs/sampling.md", "docs/comparison.md", "docs/validation.md",
                "docs/extended.md", "docs/linear_reference.md", "benchmarks/README.md"]
    pages = {path: Path(path).stem + ".html" for path in chapters}
    pages.update({"GUIDE.md": "guide.html", "benchmarks/README.md": "benchmarks.html",
                  "CHANGELOG.md": "changelog.html", "website/README.md": "builder.html"})
    chapters_md = {path: _markdown(lib, path, pages) for path in chapters}
    (folder / "api.md").write_text(chapters_md["docs/api.md"], encoding="utf8", newline="\n")
    overview = f"# AstraFit {version}\n\n> {SUMMARY}\n\nPython {python}. Install with `python -m pip install astrafit`."
    full = [overview, skill_body]
    for source, text in chapters_md.items():
        full.append(f"[Source chapter]({SITE}{pages[source]})\n\n{text.strip()}")
    (folder / "llms-full.txt").write_text("\n\n---\n\n".join(full) + "\n", encoding="utf8", newline="\n")

    links = {
        "homepage": SITE, "guide": SITE + "guide.html", "method": SITE + "method.html",
        "builder": SITE + "builder.html", "agents": AGENTS, "skill": AGENTS + "SKILL.md",
        "index": SITE + "llms.txt", "api": AGENTS + "api.md", "full": AGENTS + "llms-full.txt",
        "capabilities": AGENTS + "capabilities.json", "source": REPO,
        "pypi": f"https://pypi.org/project/astrafit/{version}/", "citation": SITE + "CITATION.cff",
    }
    capabilities = {
        "name": project["name"], "version": version, "requires_python": python,
        "license": project["license"], "description": SUMMARY,
        "install": f"python -m pip install astrafit=={version}", "import": "import astrafit as af",
        "capabilities": {
            "response": "one continuous variable", "predictors": "one or more, exact or noisy",
            "models": ["linear", "nonlinear"], "estimators": ["map", "ml"],
            "measurement_errors": ["symmetric", "asymmetric", "correlated symmetric"],
            "intrinsic_scatter": ["estimated", "fixed"],
            "comparison": ["cross-validation", "AIC", "BIC", "custom scores", "Pareto front"],
            "devices": ["cpu", "cuda"],
        },
        "assumptions": [
            "Measurement errors are independent across rows. Missing uncertainty columns imply exact values.",
            "The default Gaussian population for noisy predictors does not condition on exact predictors.",
            "The default MAP estimator uses priors. Check their scales in the units of the data.",
        ],
        "limitations": [
            "Classification and joint fitting of multiple responses are outside the model.",
            "Nonzero measurement covariance requires symmetric positive error widths for both variables.",
            "AstraFit can refit symbolic regression candidates. Formula discovery requires a separate tool.",
            "CUDA requires an NVIDIA GPU and a compatible PyTorch installation.",
        ],
        "tasks": [{"task": task, "entry": entry, "documentation": SITE + page}
                  for task, entry, page in TASKS],
        "check_fit": ["result.converged", "result.diagnostics[\"warnings\"]", "result.summary()"],
        "links": links,
    }
    (folder / "capabilities.json").write_text(
        json.dumps(capabilities, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n"
    )
    index = [
        overview, "", "## Start here", "",
        f"- [Agent guide]({AGENTS}): Run a CPU check without downloading any data.",
        f"- [Agent skill]({links['skill']}): Map measurements, fit, inspect warnings and compare models.",
        f"- [Capabilities]({links['capabilities']}): Supported tasks, assumptions and limits in JSON.",
        f"- [Python API]({links['api']}): Signatures, options and result fields in Markdown.",
        f"- [Statistical model]({links['method']}): Likelihood, priors and numerical assumptions.",
        "", "## Tasks", "",
        *[f"- [{task}]({SITE}{page})" for task, _, page in TASKS],
        "", "## Optional", "",
        f"- [Combined documentation]({links['full']}): Agent skill, user guide, API, methods and validation.",
        f"- [Fit Builder]({links['builder']}): Generate a Python script from an equation and column names.",
        f"- [Source code]({REPO})", f"- [PyPI]({links['pypi']})", f"- [Citation]({links['citation']})",
    ]
    (out / "llms.txt").write_text("\n".join(index) + "\n", encoding="utf8", newline="\n")
    items = "\n".join(f'<li><a href="../{page}">{escape(task)}</a></li>' for task, _, page in TASKS)
    return f"""<main class="agent-guide">
<h1 id="for-agents">AstraFit for AI agents</h1>
<p>{escape(SUMMARY)}</p>
<p><a href="../llms.txt">Documentation index</a> · <a href="SKILL.md">Agent skill</a> · <a href="capabilities.json">Capabilities in JSON</a></p>

<h2 id="choose">When to use AstraFit</h2>
<p>Start with an equation and a table of observations. For classification or a joint model of multiple responses, choose a different estimator. For symbolic regression, discover equations with a tool such as PySR and use AstraFit to refit them.</p>
<ul>
{items}
</ul>

<h2 id="quick-check">Check an installation</h2>
<p>Install AstraFit in a Python {escape(python.removeprefix('>='))} or newer environment.</p>
<pre class="sh"><code>python -m pip install astrafit=={escape(version)}</code></pre>
<p>This CPU example generates 120 observations locally. The true slope is 2 and the intrinsic scatter is 0.3. Both measurements have independent errors.</p>
<pre class="python"><code>{escape(example)}</code></pre>
<p>{escape(expected.strip())}</p>
<p>Before reporting estimates, read <code>fit.summary()</code> and inspect the warnings. Check that the error convention, predictor population and priors match the experiment. See the <a href="../method.html">statistical model</a>.</p>

<h2 id="skill">Give your agent the skill</h2>
<p>Share <a href="SKILL.md">SKILL.md</a> with your agent for guidance on interpreting columns, checking convergence and comparing models. The Python package and the agent skill install separately.</p>
<p>For clients supported by the <a href="https://github.com/vercel-labs/skills#quick-start">Skills CLI</a>, run</p>
<pre class="sh"><code>npx skills add ZehaoJin/AstraFit --skill astrafit</code></pre>

<h2 id="reference">Machine-readable reference</h2>
<ul>
<li><a href="../llms.txt">llms.txt</a> lists key pages by task.</li>
<li><a href="capabilities.json">capabilities.json</a> describes supported inputs, assumptions and limits.</li>
<li><a href="api.md">api.md</a> documents Python calls and result fields.</li>
<li><a href="llms-full.txt">llms-full.txt</a> combines the skill, user guide, API, methods and validation chapters.</li>
</ul>
<p>For reproducibility, record <code>af.__version__</code>, the fit settings and any warnings. See the <a href="../guide.html#citation">citation guidance</a>.</p>
</main>"""
