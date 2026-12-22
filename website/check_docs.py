"""Check the site and parse the generated Python scripts without running fits."""

import ast
import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup


root = Path(__file__).resolve().parent
dist = root / "dist"
lib = root.parent
pages = {
    p.name: BeautifulSoup(p.read_text(encoding="utf8"), "html.parser") for p in dist.glob("*.html")
}
node = os.environ.get("NODE", "node")
sources = {"guide": lib / "README.md", **{p.stem: p for p in (lib / "docs").glob("*.md")}}
if (lib / "CHANGELOG.md").exists():
    sources["changelog"] = lib / "CHANGELOG.md"
assert set(pages) == {slug + ".html" for slug in sources} | {"index.html"}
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
assert all(
    pages["guide.html"].select_one(f'a[href="{slug}.html"]') for slug in sources if slug != "guide"
)
for s in index:
    check_target("", s["url"])
for page, doc in pages.items():
    assert doc.select_one("nav .search-open") and doc.select_one("#search-dialog")
    assert not doc.select("nav a[download]")
    assert len(doc.select("[id]")) == len({e["id"] for e in doc.select("[id]")})
    for tag in doc.select("a[href],link[href],img[src],script[src],video[src]"):
        check_target(page, tag.get("href") or tag.get("src"))

intro = sources["guide"].read_text(encoding="utf8").partition("### Contents")[0]
clips = re.findall(r"^https://github\.com/user-attachments/assets/[0-9a-f-]{36}$", intro, re.M)
assert len(clips) == 1, "Use a standalone GitHub video attachment in the README"
assert clips[0] not in str(pages["guide.html"]), "The offline guide should use only the local MP4"

video = lib / "docs/assets/astrafit-walkthrough.mp4"
if video.is_file():
    player = pages["guide.html"].select_one("#walkthrough video[controls]")
    assert player is not None and (dist / player["src"]).read_bytes() == video.read_bytes()

check_notebook("examples/getting_started.ipynb")

samples = []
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
const {index, samples} = JSON.parse(require('fs').readFileSync(0,'utf8'));
assert.equal(searchDocs(index,'af.from_arrays')[0].url, 'api.html#inputs');
assert.equal(searchDocs(index,'run the tests')[0].url, 'guide.html#run-the-tests-and-examples');
for(const section of index){
    assert.ok(searchDocs(index,section.title).some(hit=>hit.url===section.url),section.url);
}
for (const [query,target] of [
    ['intrinsic scatter','guide.html#get-fitting-results'],
    ['af.from_arrays', 'api.html#inputs'],
    ['latex', 'api.html#latex-equations'],
    ['X_3_STD_PLUS', 'guide.html#load-data'],
    ['run the tests','guide.html#run-the-tests-and-examples'],
    ['rename variables', 'index.html#variable-limits'],
    ['fixed_scatter','index.html#fit-options'],
    ['strict_names','index.html#fit-options'],
    ['robust','index.html#fit-options'],
    ['censoring','index.html#fit-options'],
    ['half_cauchy','index.html#scatter-options'],
    ['scatter_log_sd','index.html#scatter-options'],
    ['posterior','index.html#intervals'],
    ['bootstrap','index.html#intervals'],
    ['starts','index.html#optimizer'],
    ['fixed coefficients','index.html#coefficient-options'],
    ['local errors', 'method.html#estimation-and-local-errors'],
    ['CV_RMSE','guide.html#rate-models']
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
    input=json.dumps(dict(index=index, samples=samples)),
    text=True,
    cwd=root,
    check=True,
)
print(f"{len(pages)} pages, {len(index)} search targets, {len(samples)} code copies verified")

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
        if kw.arg == "domain":
            assert ast.unparse(kw.value) == "allowed"
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
            assert fn.name == "allowed" and len(fn.body) == 1
            assert isinstance(fn.body[0], ast.Return)
            assert all(t.id == "x" for t in ast.walk(fn) if isinstance(t, ast.Name))
            assert not any(isinstance(n, ast.Call) for n in ast.walk(fn))
        elif kw.arg == "population" and isinstance(kw.value, ast.Call):
            assert ast.unparse(kw.value.func) == "af.GaussianMixture" and not kw.value.args
            mix = {k.arg: ast.literal_eval(k.value) for k in kw.value.keywords}
            assert set(mix) == {"names", "weights", "means", "covariances"}
        else:
            args[kw.arg] = ast.literal_eval(kw.value)
    assert args["strict_names"] is True and isinstance(args["parameters"], list)
    assert "intrinsic_scatter" not in args["parameters"]
    if args["estimator"] == "ml" or "fixed_scatter" in args:
        assert not {"scatter_prior", "scatter_median", "scatter_log_sd"}.intersection(args)
    elif args["scatter_prior"] == "half_cauchy":
        assert args["scatter_median"] > 0 and "scatter_log_sd" not in args
    else:
        assert args["scatter_prior"] == "lognormal"
        assert args["scatter_median"] > 0 and args["scatter_log_sd"] > 0
    if "censoring" in args:
        columns = next(
            n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "columns"
        )
        assert args["censoring"] in ast.literal_eval(columns.value)
print(f"{len(scripts)} generated scripts parsed successfully")
