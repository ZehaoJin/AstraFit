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


def check_target(page, link):
    url = urlsplit(link)
    if url.scheme:
        return
    file = unquote(url.path) or page
    assert (dist / file).resolve().is_relative_to(dist), link
    assert (dist / file).is_file(), link
    if url.fragment:
        assert pages[file].find(id=unquote(url.fragment)) is not None, link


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
    for tag in doc.select("a[href],link[href],img[src],script[src]"):
        check_target(page, tag.get("href") or tag.get("src"))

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
assert scripts
for script in scripts:
    tree = ast.parse(script)
    fit = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "fit"
    )
    args = {k.arg: ast.literal_eval(k.value) for k in fit.keywords}
    assert args["strict_names"] is True and isinstance(args["parameters"], list)
    if "censoring" in args:
        columns = next(
            n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "columns"
        )
        assert args["censoring"] in ast.literal_eval(columns.value)
print(f"{len(scripts)} generated scripts parsed successfully")
