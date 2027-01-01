"""Check the site and parse the generated Python scripts without running fits."""

import ast
import csv
from itertools import product
import json
from math import isfinite
import os
import re
import subprocess
from xml.etree import ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

from catalog import fit_defaults
from agent_docs import SITE
from discovery import AGENT_SLUG, canonical


root = Path(__file__).resolve().parent
dist = root / "dist"
lib = root.parent
pages = {
    p.relative_to(dist).as_posix(): BeautifulSoup(p.read_text(encoding="utf8"), "html.parser")
    for p in dist.rglob("*.html")
}
node = os.environ.get("NODE", "node")
sources = {"guide": lib / "GUIDE.md", "benchmarks": lib / "benchmarks/README.md",
           **{p.stem: p for p in (lib / "docs").glob("*.md")}}
if (lib / "CHANGELOG.md").exists():
    sources["changelog"] = lib / "CHANGELOG.md"
inside = {"flow.html", "options.html", "decisions.html"}
agent_page = AGENT_SLUG + ".html"
assert set(pages) == {slug + ".html" for slug in sources} | {"index.html", "builder.html", agent_page} | inside
index = json.loads(
    (dist / "search-index.js")
    .read_text(encoding="utf8")
    .removeprefix("const astraSections = ")
    .strip()
    .removesuffix(";")
)


def check_target(page, link, *, current_doc=None):
    url = urlsplit(link)
    if url.scheme or url.netloc:
        return
    origin = dist / page
    folder = origin.parent if page else dist
    file = (folder / unquote(url.path)).resolve() if url.path else origin
    assert file.is_relative_to(dist) and file.is_file(), (page, link)
    if url.fragment:
        target = current_doc if file == origin and current_doc is not None else pages.get(
            file.relative_to(dist).as_posix()
        )
        assert target is not None and target.find(id=unquote(url.fragment)) is not None, (page, link)


def check_site_links(text):
    """Resolve public documentation links in Markdown and HTML against this build."""
    for path in re.findall(re.escape(SITE) + r"""[^\s"<>)']*""", text):
        target = path.removeprefix(SITE)
        if not target or target.endswith("/"):
            target += "index.html"
        check_target("", target)


def check_notebook(page):
    """Render Markdown for link checks, without executing or inspecting cell outputs."""
    notebook = json.loads((dist / page).read_text(encoding="utf8"))
    original = json.loads((lib / page).read_text(encoding="utf8"))
    markdown = []
    for cell, source in zip(notebook["cells"], original["cells"], strict=True):
        if source["cell_type"] == "markdown":
            markdown.append("".join(cell["source"]))
            cell["source"] = source["source"]
    assert notebook == original, f"Unexpected changes outside notebook Markdown in {page}"
    # Parse actual links (including references, images and raw HTML) rather
    # than interpreting text in code spans or fenced examples as links.
    html = subprocess.run(
        [os.environ.get("PANDOC", "pandoc"), "--from=markdown+raw_html", "--to=html5"],
        input="\n\n".join(markdown).encode(),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.decode()
    doc = BeautifulSoup(html, "html.parser")
    links = [tag.get("href", tag.get("src")) for tag in doc.select("[href],[src]")]
    for link in links:
        check_target(page, link, current_doc=doc)
    assert links, f"No links found in {page}"
    print(f"{len(links)} notebook links verified")


assert len({s["url"] for s in index}) == len(index)
assert {s["url"].split("#")[0] for s in index} == set(pages)
home = pages["index.html"]
published = [el.text for el in ET.parse(dist / "sitemap.xml").findall(".//{*}loc")]
assert len(set(published)) == len(pages) == len(published)
assert SITE in published and SITE + "for-agents/" in published
assert all("#" not in u and not u.endswith("index.html") for u in published)
assert len({doc.title.text for doc in pages.values()}) == len(pages)
assert len({doc.head.find("meta", attrs={"name":"description"})["content"] for doc in pages.values()}) == len(pages)
assert home.select_one('a[href="for-agents/index.html"]')
assert home.select_one('meta[name="msvalidate.01"][content]')
graph = json.loads(home.select_one('script[type="application/ld+json"]').string)["@graph"]
assert {obj["@type"] for obj in graph} == {"SoftwareApplication", "SoftwareSourceCode"}
agent_files = dist / "for-agents"
manifest = json.loads((agent_files / "capabilities.json").read_text(encoding="utf8"))
assert manifest["name"] == "astrafit" and manifest["version"] == graph[0]["softwareVersion"]
assert (agent_files / "SKILL.md").read_text(encoding="utf8") == (lib / "skills/astrafit/SKILL.md").read_text(encoding="utf8")
for asset in [dist / "llms.txt", agent_files / "SKILL.md", agent_files / "api.md",
              agent_files / "llms-full.txt", agent_files / "capabilities.json"]:
    data = asset.read_text(encoding="utf8")
    assert data.strip() and "file:///" not in data
    check_site_links(data)
assert home.select_one("body.home#top #examples")
assert home.select_one('head script[defer][src="home.js"]')
assert "{{measurement}}" not in str(home) and "{{version}}" not in str(home)
assert home.select_one('#examples a[href="builder.html"]')
ast.parse(home.select_one("#python").get_text())
summary = home.select_one("#examples .summary-output pre")
assert "Warning:" in summary.get_text() and not summary.find_parent("details")
assert summary.find_next("details") == home.select_one("#examples details.warning")
assert "x_1" in summary.find_next("summary").get_text()
features = home.select('#features[role="tablist"] button[role="tab"]')
panels = home.select('main [role="tabpanel"]')
assert len(features) == len(panels) == 6
for i, (tab, panel) in enumerate(zip(features, panels, strict=True)):
    assert tab["aria-controls"] == panel["id"] and panel["aria-labelledby"] == tab["id"]
    assert tab["aria-selected"] == ("true" if i == 0 else "false")
    assert tab["tabindex"] == ("0" if i == 0 else "-1") and panel.has_attr("hidden") == (i != 0)
assert panels[0].h2.get_text(strip=True) == "Recover the trend"
assert [tag.get_text(strip=True) for tag in panels[0].select(".key span")] == [
    "True slope", "Least squares fit", "AstraFit"
]
assert pages["guide.html"].select_one('article a[href="builder.html"]')
assert pages["flow.html"].select_one('#open-builder[href="builder.html"]')
for asset in ("theme.css", "home.css", "home.js"):
    assert (dist / asset).read_bytes() == (root / "static" / asset).read_bytes(), asset
assert all(
    pages["guide.html"].select_one(f'a[href="{slug}.html"]') for slug in sources if slug != "guide"
)
for s in index:
    check_target("", s["url"])
for page, doc in pages.items():
    url = canonical(page.removesuffix(".html"))
    assert doc.select_one('link[rel="canonical"]')["href"] == url and url in published, page
    assert doc.select_one('meta[property="og:url"]')["content"] == url
    assert doc.select_one('meta[property="og:title"]')["content"] == doc.title.text
    assert doc.select_one('meta[property="og:image"]')["content"] == SITE + "social.png"
    assert (dist / "social.png").is_file()
    prefix = "../" if page == agent_page else ""
    css = [link["href"].removeprefix(prefix) for link in doc.select('link[rel="stylesheet"]')]
    section = "chapters.css" if page in inside else {
        "index.html": "home.css", "builder.html": "builder.css",
    }.get(page)
    ending = ["theme.css", section] if section else ["theme.css"]
    assert css[0] == "style.css" and css[-len(ending):] == ending, page
    assert bool(doc.select_one("head script#legacy-builder")) == (page == "index.html"), page
    assert doc.select_one("nav a.brand")["href"] == prefix + "index.html#top"
    assert doc.select_one("nav .tabs a.build")["href"] == prefix + "builder.html"
    assert doc.select_one('nav #sections a[href="' + prefix + agent_page + '"]').get_text(strip=True) == "For agents"
    assert not doc.select('a[href="index.html"]'), f"Use an explicit homepage anchor on {page}"
    assert doc.select_one("nav .search-open") and doc.select_one("#search-dialog")
    tabs = [a["href"].removeprefix(prefix) for a in doc.select("nav .tabs a")]
    assert tabs == ["index.html#top", "guide.html", "flow.html", "method.html", "api.html",
                    agent_page, "builder.html"], page
    active = [a["href"].removeprefix(prefix) for a in doc.select('nav a[aria-current="page"]')]
    current = "flow.html" if page in inside else "index.html#top" if page == "index.html" else page
    if doc.select_one("main.docs:not(.agent-guide)"):
        chapter = doc.select_one('.book a[aria-current="page"]')
        assert chapter and chapter["href"] == page, page
        assert {a["href"] for a in doc.select(".outline a")} == {
            "#" + h["id"] for h in doc.select("article h2[id], article h3[id]")
        }, page
        if page not in ("api.html", "method.html"):
            current = "guide.html"
    assert active == [current], (page, active)
    if page in inside:
        assert doc.select_one('.guide-back[href="flow.html"]')
        assert {a["href"].split("#")[0] for a in doc.select(".inside-menu a")} == inside
        assert doc.select_one(".inside-menu a[aria-current]")["href"].split("#")[0] == page
    assert not doc.select("nav a[download]")
    assert len(doc.select("[id]")) == len({e["id"] for e in doc.select("[id]")})
    for tag in doc.select("a[href],link[href],img[src],script[src],video[src]"):
        check_target(page, tag.get("href") or tag.get("src"))

readme_md = (lib / "README.md").read_text(encoding="utf8")
check_site_links(readme_md)
check_site_links((lib / "packaging/PYPI.md").read_text(encoding="utf8"))
# GitHub renders a standalone attachment URL as a player. A file link opens the MP4 blob.
header = readme_md.partition("\n## ")[0]
clips = re.findall(r"\n\n(https://github\.com/user-attachments/assets/[0-9a-f-]{36})(?=\n\n)", header)
assert len(clips) == 1, "Keep the GitHub walkthrough URL in its own README paragraph"
assert "docs/assets/astrafit-walkthrough.mp4" not in header
assert clips[0] not in str(pages["guide.html"]), "The website should play the local MP4"

readme = BeautifulSoup(readme_md, "html.parser")
for image in readme.select("img[src], source[srcset]"):
    url = urlsplit(image.get("src") or image["srcset"])
    if not url.scheme and not url.netloc:
        assert (lib / unquote(url.path)).is_file(), url.path

intro = sources["guide"].read_text(encoding="utf8").partition("### Contents")[0]
assert "](docs/assets/astrafit-walkthrough.mp4)" in intro
assert "github.com/user-attachments/" not in intro
assert all((lib / "examples" / item.name).is_file() or item.name == "record_lesson.py"
           for item in (dist / "examples").iterdir() if item.is_file()), "Stale offline example"

video = lib / "docs/assets/astrafit-walkthrough.mp4"
if video.is_file():
    assert home.select_one("button#watch")
    assert home.select_one("dialog#film video[controls]")["src"] == video.relative_to(lib).as_posix()
    assert pages["guide.html"].select_one('article a[href="#walkthrough"]')
    player = pages["guide.html"].select_one("#walkthrough video[controls]")
    assert player is not None and (dist / player["src"]).read_bytes() == video.read_bytes()
else:
    assert not home.select("#watch, #film")

check_notebook("examples/getting_started.ipynb")

flow = pages["flow.html"]
steps = [s["id"] for s in flow.select(".stages > section")]
assert len(steps) == 9 and [a["href"] for a in flow.select(".map .node")] == ["#" + s for s in steps]
assert [x["url"] for x in index if x["page"] == "Code walkthrough"] == ["flow.html#" + s for s in steps]

# Topic IDs are also the public deep links. Check the chapter order, source
# markup, generated pages and search index together to catch stale builds.
chapters = {
    "Statistical model": ["start", "population"],
    "Fitting methodology": ["score", "estimation", "integrate"],
    "Results & assessment": ["read-fit", "predictions", "check"],
}
source = BeautifulSoup((root / "learn.html").read_text(encoding="utf8"), "html.parser")
for document in (source, flow):
    groups = document.select("#guide-lessons > [data-chapter]")
    assert [g["data-chapter"] for g in groups] == list(chapters)
    for group in groups:
        name = group["data-chapter"]
        assert [s["id"] for s in group.select("section")] == chapters[name], name

guide_pages = flow.select("#guide-lessons section.guide-page")
guide_index = [x for x in index if x["page"] == "Interactive guide"]
assert [p["id"] for p in guide_pages] == [key for ids in chapters.values() for key in ids]
guide_fields = []
for original, page, entry in zip(source.select("#guide-lessons section"), guide_pages, guide_index, strict=True):
    key = page["id"]
    assert page.has_attr("hidden") and page.h1["tabindex"] == "-1", key
    assert entry["url"] == "flow.html#" + key, key
    assert entry["title"] == page.h1.get_text(strip=True) == original.h1.get_text(strip=True), key
    assert page.parent["data-chapter"] in entry["text"] and page["data-short"] in entry["text"], key
    assert len(page.select("[data-lab]")) == 1, key
    assert page.select_one("[data-lab]")["data-lab"] == original.select_one("[data-lab]")["data-lab"], key
    for attr in ("data-short", "data-trace", "data-rule", "data-fields"):
        assert page.get(attr) == original.get(attr), (key, attr)
    guide_fields.extend(page.get("data-fields", "").split())
    stage, rule = page["data-trace"], page["data-rule"]
    assert stage in steps and pages["decisions.html"].find(id=rule), key
    detail = page.select_one("div.deeper")
    assert detail and detail.h2.get_text(strip=True) == "AstraFit implementation", key
    if key == "start":
        assert page.select_one(".deeper + .reproduce [data-preview]")
        assert page.select_one(".deeper [data-limits]") and page.select_one(".deeper [data-residuals]")
    notes = original.select("p.technical")
    assert notes and detail.select("p.technical") == notes == page.select("p.technical"), key
    assert [a["href"] for a in detail.select(".further a")] == [
        "options.html#stage-" + stage, "decisions.html#" + rule, "#" + stage
    ], key

assert len(set(guide_fields)) == len(guide_fields) == 40
assert len({page.select_one("[data-lab]")["data-lab"] for page in guide_pages}) == len(guide_pages)
for target, modules in {
    "flow.html": [
        "fit-example.js", "lesson-data.js", "guide-config.js", "settings.js", "experiments.js",
        "lessons.js", "measurement.js", "inference.js", "results.js", "limits.js", "topic-examples.js", "learn.js", "flow.js",
    ],
    "builder.html": ["guide-config.js", "error-widths.js", "error-pairs.js", "builder.js"],
}.items():
    assert [s["src"] for s in pages[target].select("script[src]") if s["src"] in modules] == modules
    for module in modules:
        assert (dist / module).read_bytes() == (root / "static" / module).read_bytes(), module
assert flow.select_one('button#show-fit[aria-controls="my-fit"]')
assert flow.select_one("dialog#my-fit #view-code") and flow.select_one("dialog#my-fit #open-builder")
assert flow.select_one("dialog#code-view #preview-host")
print(f"{len(chapters)} guide chapters, {len(guide_pages)} topics and {len(guide_fields)} settings verified")

demo_file = dist / "examples/record_lesson.py"
assert demo_file.read_bytes() == (root / "record_lesson.py").read_bytes()
ast.parse(demo_file.read_text(encoding="utf8"))
lesson = (dist / "lesson-data.js").read_text(encoding="utf8").split("const lessonData = ")[1]
demo = json.loads(lesson.splitlines()[0].removesuffix(";"))
assert demo["version"] == "1.4.2" and "AstraFit 1.4.2" in (root / "learn.html").read_text(encoding="utf8")
assert len(demo["y"]) == len(demo["trueY"]) == len(demo["truth"]) == 64
assert [c["sigma"] for c in demo["cases"]] == [0, .4, .9]
assert demo["grid"] == {
    "sigma": [i/10 for i in range(10)],
    "yScale": [i/10 for i in range(1, 7)],
    "intrinsic": [0, .15, .35, .55, .75],
}
grid = {
    (sigma, scale, intrinsic, split, varying, rho)
    for sigma, scale, intrinsic, split, varying, rho in product(
        demo["grid"]["sigma"], demo["grid"]["yScale"], demo["grid"]["intrinsic"],
        (False, True), (False, True), (0, .6, -.6))
    if not rho or (sigma and not split)
}
keys = ("sigma", "yScale", "intrinsic", "split", "varying", "rho")
measurements = {tuple(c[k] for k in keys): c for c in demo["measurements"]}
assert len(demo["measurements"]) == len(grid) == 2280 and measurements.keys() == grid
for vector in demo["vectors"]:
    assert len(vector) == 64 and all(map(isfinite, vector))
for case in measurements.values():
    for key in ("x", "y", "trueY", "lower", "upper"):
        assert 0 <= case[key] < len(demo["vectors"])
        case[key] = demo["vectors"][case[key]]
for (sigma, scale, intrinsic, split, varying, rho), case in measurements.items():
    assert isinstance(case["warnings"], list) and all(isinstance(w, str) for w in case["warnings"])
    assert case["x"] == measurements[sigma, .2, .35, False, False, 0]["x"]
    assert case["y"] == measurements[.4, scale, intrinsic, split, varying, rho]["y"]
    assert case["trueY"] == measurements[0, .2, intrinsic, False, False, 0]["trueY"]
    for i, (lo, hi) in enumerate(zip(case["lower"], case["upper"])):
        width = scale * (.4 + 1.2*i/63) if varying else scale
        expected = (.5*width, 1.5*width) if split else (width, width)
        assert abs(lo-expected[0]) < 1e-8 and abs(hi-expected[1]) < 1e-8
        line = 2 * demo["truth"][i] + 1
        expected_y = line + intrinsic / .35 * (demo["trueY"][i] - line)
        assert abs(case["trueY"][i] - expected_y) < 5e-8
    assert all(isfinite(case[k]) for k in ("slope", "intercept", "se", "scatter"))
    assert case["se"] > 0 and case["scatter"] > 0
    x, y = case["x"], case["y"]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    slope = sum((u-mx)*(v-my) for u,v in zip(x,y)) / sum((u-mx)**2 for u in x)
    assert abs(case["naive"][0] - slope) < 1e-7
    assert abs(case["naive"][1] - (my - slope*mx)) < 1e-7

# Compare the static illustration with the corresponding interactive experiment.
plot = json.loads(home.select_one('script#measurements[type="application/json"]').string)
record = measurements[.9, .2, .35, False, False, 0]
for key in ("x", "y", "sigma", "yScale", "naive", "slope", "intercept"):
    assert plot[key] == record[key], key
assert [tag.get_text(strip=True) for tag in panels[0].select(".key b")] == [
    "2.00", f'{record["naive"][0]:.2f}', f'{record["slope"]:.2f}'
]

# The summary and prediction figures reuse only the three baseline fits.
for case in demo["cases"]:
    base = measurements[case["sigma"], .2, .35, False, False, 0]
    assert base["y"] == demo["y"]
    assert len(base["warnings"]) == int(case["sigma"] > 0)
    assert all(w.startswith("Scatter may be hard to resolve.") for w in base["warnings"])
    for name in ("x", "slope", "intercept", "scatter", "se", "naive"):
        assert case[name] == base[name], name
    assert all(len(case[k]) == 64 for k in ("x", "mean", "sd"))
    assert all(isfinite(case[k]) and case[k] > 0 for k in ("scatterSE", "interceptSE"))
    # Positive definite coefficient covariance implies finite positive
    # uncertainty for the fitted mean at any real x, including the slider range.
    assert abs(case["slopeInterceptCov"]) < case["se"] * case["interceptSE"]
exact, small, large = demo["cases"]
assert exact["x"] == exact["mean"] == demo["truth"]
assert exact["naive"][0] > small["naive"][0] > large["naive"][0]
assert exact["se"] < small["se"] < large["se"]


def improved(i):
    return abs(large["mean"][i] - demo["truth"][i]) < abs(large["x"][i] - demo["truth"][i])


assert improved(35) and not improved(30)
for section in flow.select(".stages > section"):
    listings = section.select(".implementation details")
    assert listings
    for item in listings:
        filename = item.summary.get_text().split(" ")[0]
        first, last = map(int, re.findall(r"\d+", item.small.get_text()))
        lines = (lib / "astrafit" / filename).read_text(encoding="utf8").splitlines()
        assert item.code.get_text() == "\n".join(lines[first-1:last]), filename

example = (dist / "fit-example.js").read_text(encoding="utf8")
trace = json.loads(example.split("const fitExample = ")[1].strip().removesuffix(";"))
assert trace["version"] == flow.select_one(".brand span").get_text()
assert flow.select_one("#recorded-warnings") and isinstance(trace["warnings"], list)
assert all(isinstance(w, str) and w.strip() for w in trace["warnings"])
with (dist / "examples/synthetic_data.csv").open(encoding="utf8") as f:
    observations = list(csv.DictReader(f))
assert len(trace["mass"]) == len(observations) == int(flow.select_one("#observation")["max"])
assert sum(x < 0 for x in trace["rows"]["x_3"]) == 4
assert sum(x > 1 for x in trace["rows"]["x_3"]) == 1
for i, observation in enumerate(observations):
    for name, value in observation.items():
        if name != "y_true":
            assert trace["rows"][name][i] == float(value)
    assert abs(sum(trace["mass"][i]) - 1) < 1e-5
    assert 0 <= trace["rows"]["latent3"][i] <= 1
    assert abs(trace["rows"]["nll"][i] + trace["rows"]["conditional"][i]) < 1e-7
assert len(trace["trace"]) == int(flow.select_one("#iteration")["max"]) + 1
assert round(trace["trace"][-1][-1], 5) == .10972
assert [round(row["cv_rmse"], 3) for row in trace["comparison"]] == [.196, .444]
rows = trace["rows"]
misses = [[abs(v-y) for v,y in zip(rows[name], rows["y"])] for name in ("heldOut", "quadratic")]
assert misses[0][13] > misses[1][13]
assert sum(a < b for a,b in zip(*misses)) == 170
for errors, result in zip(misses, trace["comparison"]):
    assert abs((sum(e**2 for e in errors)/len(errors))**.5 - result["cv_rmse"]) < 1e-7
print(f"{len(measurements)} measurement scenarios, 3 baseline covariances and 2 held-out comparisons verified")
samples = [el.get_text() for el in flow.select("article .snippet pre code")]
assert len(samples) == len(flow.select("article .copy-snippet"))
assert len(pages[agent_page].select("article .copy-snippet")) == 3
for item in pages[agent_page].select("article .snippet pre"):
    if "python" in item.get("class", []):
        ast.parse(item.code.get_text())
    samples.append(item.code.get_text())
for snippet in flow.select("section > .snippet, section > div > .snippet, section > details:not(.implementation) .snippet"):
    ast.parse(snippet.code.get_text())
print(f"{len(steps)} walkthrough steps, {len(observations)} observations and {len(flow.select('.implementation details'))} source listings verified")

catalog = pages["options.html"]
assert len(catalog.select(".entry.fit")) == 35
# Keep the Builder inventory in sync with the Python-derived option catalog.
coverage = (root / "fit-builder-coverage.md").read_text(encoding="utf8")
fit_names = {tag["id"][4:].replace("-", "_") for tag in catalog.select(".entry.fit")}
listed = [name for row in coverage.splitlines() if row.startswith("| ")
          for cell in row.split("|") if cell.strip().startswith("`")
          for name in re.findall(r"`(\w+)`", cell)]
assert sorted(listed) == sorted(fit_names), "List each fit keyword once in the Builder coverage tables"
assert len(catalog.select(".entry.api")) == 57
assert sum(len(tag.get_text().split(", ")) for tag in catalog.select(".entry.fields > summary span")) == 77
for entry in catalog.select(".entry"):
    assert entry["data-stage"] in steps
    assert any(s["url"] == "options.html#" + entry["id"] for s in index)
for item in catalog.select(".declaration"):
    filename, start, end = re.fullmatch(
        r"Source · (\w+\.py) L(\d+)–(\d+)", item.summary.get_text()
    ).groups()
    lines = (lib / "astrafit" / filename).read_text(encoding="utf8").splitlines()
    code = item.select_one("pre code").get_text()
    assert code == "\n".join(lines[int(start)-1:int(end)]), filename
    samples.append(code)

choices = pages["decisions.html"]
payload = (dist / "routes.js").read_text(encoding="utf8").split("const fitRoutes = ")[1]
probes = json.loads(payload.strip().removesuffix(";"))
assert probes["version"] == trace["version"]
routes = probes["routes"]
axes = [[o["value"] for o in control.select("option")] for control in choices.select(".scenario select")]
assert len(routes) == 360 and set(routes) == {"|".join(case) for case in product(*axes)}
assert all(b["data-case"] in routes for b in choices.select("[data-case]"))
print("35 fit arguments, 57 API entries, 77 attributes and 360 likelihood paths verified")
for slug, path in sources.items():
    src = (lib / path).read_text(encoding="utf8")
    expected = re.findall(r"^```[^\n]*\n(.*?)\n```", src, re.M | re.S)
    page = pages[slug + ".html"]
    actual = [el.get_text() for el in page.select("article .snippet pre code")]
    assert actual == expected, (slug, "copied code differs from Markdown")
    assert len(page.select(".copy-snippet")) == len(page.select("pre")) == len(expected)
    samples.extend(actual)

subprocess.run(
    [
        node,
        "-e",
        r"""
const assert = require('node:assert/strict');
const {copySnippet, searchDocs} = require('./dist/docs.js');
const {index, samples, routes, guideFields, redirect} = JSON.parse(require('fs').readFileSync(0,'utf8'));
const {defaults, url} = require('./dist/guide-config.js');
const legacy = new (require('node:vm').Script)(redirect);
function destination(address) {
    const location = new URL(address);
    let result;
    location.replace = path => { result = path; };
    legacy.runInNewContext({location, window: {addEventListener() {}}});
    return result;
}
const site = "https://example.org/AstraFit/";
const offline = "file:///docs/index.html";
assert.equal(destination(site + "index.html"), "builder.html");
assert.equal(destination("http://localhost/index.html?from=readme"), "builder.html?from=readme");
assert.equal(destination(site + "?from=homepage"), undefined);
for (const address of [site, site + "index.html", offline]) {
    for (const hash of ["#top", "#examples"]) assert.equal(destination(address + hash), undefined);
    for (const view of ["guided", "preview"]) {
        const target = url(defaults, view);
        assert.ok(target.startsWith("builder.html#" + view + "?"));
        const hash = target.slice(target.indexOf("#"));
        assert.equal(destination(address + "?v=1" + hash), "builder.html?v=1" + hash);
    }
    for (const {url} of index.filter(s => s.url.startsWith("builder.html#"))) {
        assert.equal(destination(address + url.slice(url.indexOf("#"))), url);
    }
}
assert.equal(destination(site), undefined);
assert.equal(destination(offline), undefined);
assert.deepEqual(guideFields.sort(), Object.keys(defaults).sort(), 'Each guide setting needs one topic');
const {explainRoute} = require('./dist/decisions.js');
for (const [key, result] of Object.entries(routes)) {
    const steps = explainRoute(key, result);
    assert.equal(steps.length, result.error ? 2 : 4, key);
    assert.ok(steps.every(s => s.title && s.detail && !s.detail.includes('undefined')), key);
    if (result.error) assert.equal(steps[0].detail, result.error);
    else if (result.grid !== 'none') assert.ok(steps[2].title.includes('Sobol'), key);
}
assert.equal(searchDocs(index,'af.from_arrays')[0].url, 'options.html#api-from-arrays');
assert.equal(searchDocs(index,'scatter_prior')[0].url, 'options.html#fit-scatter-prior');
assert.equal(searchDocs(index,'automatic decisions')[0].url, 'decisions.html#routing');
assert.equal(searchDocs(index,'run the tests')[0].url, 'guide.html#run-the-tests-and-examples');
for(const section of index){
    assert.ok(searchDocs(index,section.title).some(hit=>hit.url===section.url),section.url);
}
for (const [query,target] of [
    ['homepage','index.html#top'],
    ['AI agents','for-agents/index.html#for-agents'],
    ['first fit','index.html#examples'],
    ['intrinsic scatter','guide.html#get-fitting-results'],
    ['af.from_arrays', 'api.html#inputs'],
    ['latex', 'api.html#latex-equations'],
    ['X_3_STD_PLUS', 'guide.html#load-data'],
    ['run the tests','guide.html#run-the-tests-and-examples'],
    ['rename variables', 'builder.html#variable-limits'],
    ['coefficient bounds', 'builder.html#physical-support'],
    ['suggested csv header', 'builder.html#variable-limits'],
    ['custom error columns', 'builder.html#error-sources'],
    ['predefined folds', 'builder.html#fit-options'],
    ['custom integration sample count', 'builder.html#optimizer'],
    ['correlated measurement errors', 'builder.html#measurement-errors'],
    ['fixed_scatter','builder.html#fit-options'],
    ['strict_names','builder.html#fit-options'],
    ['robust','builder.html#fit-options'],
    ['censoring','builder.html#fit-options'],
    ['half_cauchy','builder.html#scatter-options'],
    ['scatter_log_sd','builder.html#scatter-options'],
    ['posterior','builder.html#intervals'],
    ['bootstrap','builder.html#intervals'],
    ['starts','builder.html#optimizer'],
    ['fixed coefficients','builder.html#coefficient-options'],
    ['local errors', 'method.html#estimation-and-local-errors'],
    ['_scatter_step', 'flow.html#intervals'],
    ['row likelihood', 'flow.html#likelihood'],
    ['CV_RMSE','guide.html#rate-models'],
    ['measurement errors','flow.html#start'],
    ['choose settings','flow.html#start'],
    ['measurement formats','flow.html#start'],
    ['intrinsic scatter','flow.html#start'],
    ['predictor population','flow.html#population'],
    ['marginalization','flow.html#score'],
    ['parameter estimation','flow.html#estimation'],
    ['uncertain inputs','flow.html#integrate'],
    ['parameter uncertainty','flow.html#read-fit'],
    ['predictions','flow.html#predictions'],
    ['check a fit','flow.html#check'],
    ['cross-validation','flow.html#check']
]) assert.ok(searchDocs(index,query).some(hit=>hit.url===target), query);
for (const query of ['   ', '[]', 'unknownterm123']) assert.deepEqual(searchDocs(index,query),[]);
let copied;
Object.defineProperty(globalThis,'navigator',{value:{clipboard:{writeText:s=>copied=s}},configurable:true});
(async()=>{
    for (const textContent of samples) {
        const label={};
        const button={closest:()=>({querySelector:()=>({textContent})}),querySelector:()=>label};
        await copySnippet(button);
        clearTimeout(button.feedback);
        assert.equal(label.textContent,'Copied!');
        assert.equal(copied,textContent);
    }
})().catch(err=>{console.error(err); process.exitCode=1});
""",
    ],
    input=json.dumps(dict(index=index, samples=samples, routes=routes, guideFields=guide_fields,
                          redirect=home.select_one("head script#legacy-builder").string)),
    text=True,
    cwd=root,
    check=True,
)
print(f"{len(pages)} pages, {len(index)} search targets, {len(samples)} code copies verified")

def module_source(name):
    path = lib / "astrafit" / (name + ".py")
    source = path.read_text(encoding="utf8")
    return ast.parse(source), source


# Check generated calls against the same Python sources as the options reference.
defaults = {k: ast.literal_eval(v[0]) for k, v in fit_defaults(module_source).items()}
defaults["scatter_prior"] = "lognormal"  # Effective MAP default for free scatter.
builder = subprocess.run([node, "check.cjs"], cwd=root, check=True, stdout=subprocess.PIPE)
scripts = json.loads(builder.stdout)
assert len(scripts) >= 31
for script in scripts:
    tree = ast.parse(script)
    fit = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "fit"
    )
    args = {}
    for kw in fit.keywords:
        if kw.arg is None:
            call = kw.value
            assert ast.unparse(call.func) == "af.calibrate_scatter"
            assert len(call.args) == 1 and ast.literal_eval(call.args[0]) > 0
            prior = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
            assert prior["family"] in {"lognormal", "half_cauchy", "half_normal", "exponential"}
            assert 0 < prior["probability"] < 1 and prior.get("log_sd", 1) > 0
            assert not any(k.arg in {"scatter_prior", "scatter_median", "scatter_log_sd",
                                     "fixed_scatter", "estimator"} for k in fit.keywords)
        elif kw.arg == "domain":
            assert ast.unparse(kw.value) == "allowed"
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
            assert fn.name == "allowed" and len(fn.body) == 1
            assert isinstance(fn.body[0], ast.Return)
            assert all(t.id == "x" for t in ast.walk(fn) if isinstance(t, ast.Name))
            assert not any(isinstance(n, ast.Call) for n in ast.walk(fn))
        elif kw.arg == "cv" and isinstance(kw.value, ast.Subscript):
            assert ast.unparse(kw.value.value) == "data"
            args["cv"] = ast.literal_eval(kw.value.slice)
            assert isinstance(args["cv"], str)
        elif kw.arg == "population" and isinstance(kw.value, ast.Call):
            assert ast.unparse(kw.value.func) == "af.GaussianMixture" and not kw.value.args
            mix = {k.arg: ast.literal_eval(k.value) for k in kw.value.keywords}
            assert set(mix) == {"names", "weights", "means", "covariances"}
        else:
            args[kw.arg] = ast.literal_eval(kw.value)
    assert args["strict_names"] is True and isinstance(args["parameters"], list)
    assert "intrinsic_scatter" not in args["parameters"]
    for key, value in args.items():
        assert value != defaults[key], f"Redundant af.fit option {key}={value!r}"
    if "exclude" in args or "domain" in {kw.arg for kw in fit.keywords}:
        assert "integration" not in args
    assert (0, 10) not in args.get("priors", {}).values()
    if args.get("estimator", defaults["estimator"]) == "ml" or "fixed_scatter" in args:
        assert not {"scatter_prior", "scatter_median", "scatter_log_sd"}.intersection(args)
    else:
        assert args.get("scatter_median", defaults["scatter_median"]) > 0
        if "scatter_prior" in args:
            assert args["scatter_prior"] in ("half_cauchy", "half_normal", "exponential") and "scatter_log_sd" not in args
        else:
            assert args.get("scatter_log_sd", defaults["scatter_log_sd"]) > 0
    columns = next(
        ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "columns"
    )
    assert len(columns) == len(set(columns))
    if "cv" in args:
        if isinstance(args["cv"], str):
            assert args["cv"] in columns
        else:
            assert isinstance(args["cv"], int) and args["cv"] >= 2
    if "samples" in args:
        size = args["samples"]
        assert isinstance(size, int) and size >= 2 and size & (size - 1) == 0
    for var, widths in args.get("errors", {}).items():
        assert var in columns
        for width in widths if isinstance(widths, tuple) else (widths,):
            assert width in columns if isinstance(width, str) else width > 0
    if "censoring" in args:
        assert args["censoring"] in columns
    pairs = {k: args[k] for k in ("correlations", "covariance") if k in args}
    seen = set()
    for kind, mapping in pairs.items():
        for (a, b), value in mapping.items():
            assert a in columns and b in columns and a != b
            assert frozenset([a, b]) not in seen
            seen.add(frozenset([a, b]))
            if isinstance(value, str):
                assert value in columns
            elif kind == "correlations":
                assert -1 < value < 1
    measurements = {k: args[k] for k in ("errors", "correlations", "covariance") if k in args}
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "predictive_interval":
            assert {k.arg: ast.literal_eval(k.value) for k in call.keywords
                    if k.arg in ("errors", "correlations", "covariance")} == measurements
print(f"{len(scripts)} generated scripts parsed successfully")
