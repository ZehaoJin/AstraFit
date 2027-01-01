"""Build AstraFit's static pages and offline search index with Pandoc."""

import ast
from functools import cache
from pathlib import Path, PurePosixPath
import json, os, posixpath, re, shutil, subprocess, tomllib
from urllib.parse import unquote, urlsplit
from html import escape
from bs4 import BeautifulSoup
from catalog import build_catalog
from home_data import measurement
from reading import color_python, reading_page
from agent_docs import generate_agent_docs
from discovery import AGENT_SLUG, metadata, write_sitemap

here = Path(__file__).resolve().parent
lib = here.parent
project = tomllib.loads((lib / "pyproject.toml").read_text(encoding="utf8"))["project"]
version = project["version"]
out = here / "dist"
out.mkdir(exist_ok=True)
(out / "examples").mkdir(exist_ok=True)
for name in ["style.css", "theme.css", "home.css", "home.js", "builder.css", "builder-ui.js", "chapters.css", "social.png",
             "builder.js", "formula.js", "mixture.js", "error-widths.js", "error-pairs.js", "docs.js",
             "flow.css", "flow.js", "fit-example.js", "inside.css", "options.js",
             "decisions.js", "routes.js", "learn.css", "learn.js", "settings.js", "lesson-data.js",
             "guide-config.js", "experiments.js", "lessons.js", "measurement.js",
             "inference.js", "results.js", "limits.js", "limits.css", "topic-examples.js", "measurement.css"]:
    shutil.copyfile(here / "static" / name, out / name)
shutil.copyfile(here / "record_lesson.py", out / "examples" / "record_lesson.py")
for name in [
    "synthetic_data.csv",
    "getting_started.ipynb",
    "generate_data.py",
    "quickstart.py",
    "search.py",
    "physical_domain.py",
]:
    shutil.copyfile(lib / "examples" / name, out / "examples" / name)
for name in ["LICENSE", "CITATION.cff"]:
    shutil.copyfile(lib / name, out / name)
shutil.copyfile(lib / "docs/assets/astrafit.svg", out / "astrafit.svg")
pandoc = os.environ.get("PANDOC", "pandoc")
header = """<header><nav>
<a class="brand" href="index.html#top"><img src="astrafit.svg" width="44" height="36" alt="">AstraFit <span>{{version}}</span></a>
<div class="tabs">
  <div id="sections">
    <a href="index.html#top">Overview</a><a href="guide.html">User guide</a>
    <a href="flow.html">Interactive guide</a><a href="method.html">Theory</a><a href="api.html">API</a>
    <a href="for-agents/index.html">For agents</a>
  </div>
  <a href="builder.html" class="build"><span>Fit Builder <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12h17m-6-6 6 6-6 6"/></svg></span></a>
</div>
<button class="search-open" type="button" aria-label="Search documentation" aria-haspopup="dialog" aria-controls="search-dialog" aria-keyshortcuts="/ Control+k Meta+k">
<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="7.25"/><path d="m16 16 5 5"/></svg>
<span>Search</span><kbd>/</kbd></button>
<a class="github" href="https://github.com/ZehaoJin/AstraFit" aria-label="AstraFit on GitHub">
  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 .8a11.4 11.4 0 0 0-3.6 22.2c.6.1.8-.25.8-.55v-2.13c-3.23.7-3.9-1.34-3.9-1.34-.53-1.38-1.3-1.7-1.3-1.7-1.04-.7.08-.69.08-.69 1.17.08 1.78 1.2 1.78 1.2 1.03 1.75 2.71 1.24 3.37.95.1-.75.39-1.26.72-1.55-2.55-.29-5.24-1.28-5.24-5.7 0-1.26.45-2.29 1.19-3.1-.12-.3-.51-1.46.11-3.06 0 0 .98-.31 3.18 1.18a11 11 0 0 1 5.8 0c2.2-1.49 3.18-1.18 3.18-1.18.63 1.6.23 2.76.11 3.06a4.5 4.5 0 0 1 1.2 3.1c0 4.44-2.7 5.4-5.27 5.68.42.36.78 1.06.78 2.15v3.13c0 .3.21.67.8.55A11.4 11.4 0 0 0 12 .8Z"/></svg>
</a>
<button class="site-menu" type="button" aria-expanded="false" aria-controls="sections" aria-label="Menu">
  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 6h20M2 12h20M2 18h20"/></svg>
</button>
</nav></header>
<dialog id="search-dialog" aria-label="Search documentation">
  <div class="search-field">
    <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="7.25"/><path d="m16 16 5 5"/></svg>
    <input id="search-text" type="search" role="combobox" aria-autocomplete="list" aria-label="Search all documentation" aria-controls="search-results" aria-expanded="true" placeholder="Search all documentation" maxlength="140" autocomplete="off" spellcheck="false" autofocus>
    <button class="search-close" type="button" aria-label="Close search">Esc</button>
  </div>
  <p id="search-status" role="status"></p>
  <div id="search-results" role="listbox" aria-label="Matching sections"></div>
  <div class="search-help"><span><kbd>↑</kbd> <kbd>↓</kbd> Navigate</span><span><kbd>Enter</kbd> Open</span><span><kbd>Esc</kbd> Close</span></div>
</dialog>""".replace(
    "{{version}}", escape(version)
)

search_index = []


def index_page(doc, slug, page):
    """Keep a link per section, including standalone collapsible sections."""
    if slug == "builder":
        for tag in doc.select("section[id], #measurement-errors, #physical-support, #output, details[id]"):
            heading = tag.select_one("h2, .codehead > div, summary")
            name = heading.get_text(" ", strip=True)
            if tag.get("id") == "output":
                text = "Copy the generated Python script for af.fit() and run it in a notebook or terminal."
            else:
                text = tag.get("data-search", "") + " " + tag.get_text(" ", strip=True)
            search_index.append(
                dict(
                    page=page,
                    title=name,
                    url="builder.html#" + tag["id"],
                    text=" ".join(text.split()),
                )
            )
        return
    entry = None
    for tag in doc.find_all(recursive=False):
        if tag.name in ("h1", "h2", "h3", "details"):
            name = (tag.summary if tag.name == "details" else tag).get_text(" ", strip=True)
            if not tag.get("id"):
                tag["id"] = re.sub("[^a-z0-9]+", "-", name.lower()).strip("-")
            entry = dict(page=page, title=name, url=f'{slug}.html#{tag["id"]}', text="")
            search_index.append(entry)
            if tag.name != "details":
                continue
        if entry is not None:
            text = " ".join(
                t.strip()
                for t in tag.find_all(string=True)
                if t.parent.name not in ("annotation", "summary")
            )
            entry["text"] = " ".join((entry["text"] + " " + text).split())


def add_copy_buttons(doc):
    for pre in doc.select("pre"):
        if not pre.code:
            continue
        language = next(iter(pre.get("class", [])), "")
        lang = {"python": "Python", "sh": "Shell", "bash": "Shell"}.get(
            language, escape(language) or "Text"
        )
        frame = pre.wrap(doc.new_tag("div", attrs={"class": "snippet"}))
        tools = BeautifulSoup(
            f"""<div class="snippet-bar">
          <span>{lang}</span>
          <button type="button" class="copy-snippet">
            <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="8" width="11" height="13" rx="2"/><path d="M15 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h4"/></svg>
            <span aria-live="polite">Copy code</span>
          </button>
        </div>""",
            "html.parser",
        )
        frame.insert(0, tools.div)
        pre["tabindex"] = "0"


@cache
def module_source(module):
    """Read package code as text. Building the docs does not import AstraFit."""
    if not module.isidentifier():
        raise ValueError(module)
    code = (lib / "astrafit" / (module + ".py")).read_text(encoding="utf8")
    return ast.parse(code), code.splitlines()


def build_flow():
    doc = BeautifulSoup((here / "flow.html").read_text(encoding="utf8"), "html.parser")
    for section in doc.select(".stages > section"):
        refs = section["data-source"].split()
        del section["data-source"]
        node = doc.select_one(f'.map a[href="#{section["id"]}"]')
        text = " ".join([node.get_text(" ", strip=True), *section.stripped_strings, *refs])
        search_index.append(dict(page=inside["flow"], title=section.h2.get_text(strip=True),
                                 url="flow.html#" + section["id"], text=" ".join(text.split())))
        source = doc.new_tag("details", attrs={"class": "implementation"})
        title = doc.new_tag("summary")
        title.string = "Read the Python source"
        source.append(title)
        for ref in refs:
            module, *parts = ref.split(".")
            node, lines = module_source(module)
            for part in parts:
                node = next((n for n in node.body if getattr(n, "name", "") == part), None)
                if node is None:
                    raise ValueError(f"Missing walkthrough function: {ref}")
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            excerpt = "\n".join(lines[first - 1:node.end_lineno])
            listing = BeautifulSoup(
                f'<details><summary>{module}.py · {".".join(parts)}() '
                f'<small>L{first}–{node.end_lineno}</small></summary>'
                f'<pre class="python"><code>{escape(excerpt)}</code></pre></details>',
                "html.parser",
            )
            source.append(listing.details)
        related = doc.new_tag("a", href="options.html#stage-" + section["id"],
                              attrs={"class": "stage-options"})
        related.string = "Explore options and defaults for this step →"
        section.append(related)
        section.append(source)
    add_copy_buttons(doc)
    return doc


inside = {"flow": "Code walkthrough", "options": "Options & defaults", "decisions": "Automatic decisions"}


def build_inside(slug):
    if slug == "flow":
        doc = build_flow()
    elif slug == "options":
        filters, entries = build_catalog(module_source, search_index)
        text = (here / "options.html").read_text(encoding="utf8")
        doc = BeautifulSoup(text.replace("{{filters}}", filters).replace("{{entries}}", entries),
                            "html.parser")
        add_copy_buttons(doc)
    else:
        doc = BeautifulSoup((here / "decisions.html").read_text(encoding="utf8"), "html.parser")
        for tag in doc.select("#routing, .rules > details"):
            heading = tag.summary.get_text(strip=True) if tag.summary else "Automatic decisions"
            search_index.append(dict(page=inside[slug], title=heading,
                                     url="decisions.html#" + tag["id"],
                                     text=" ".join(tag.stripped_strings)))
    menu = doc.new_tag("div", attrs={"class": "inside-menu", "role": "navigation",
                                     "aria-label": "Technical reference"})
    for page, name in inside.items():
        link = doc.new_tag("a", href="flow.html#measurements" if page == "flow" else page + ".html")
        link.string = name
        if slug == page:
            link["aria-current"] = "page"
        menu.append(link)
    doc.select_one(".intro").insert_after(menu)
    back = doc.new_tag("a", href="flow.html", attrs={"class": "guide-back"})
    back.string = "← Interactive guide"
    doc.select_one(".intro").insert_before(back)
    if slug == "flow":
        lesson = BeautifulSoup((here / "learn.html").read_text(encoding="utf8"), "html.parser")
        for topic in lesson.select("#guide-lessons section"):
            topic["class"] = "guide-page"
            topic["hidden"] = ""
            topic.h1["tabindex"] = "-1"
            title = topic.h1.get_text(strip=True)
            keys = [topic.parent["data-chapter"], topic["data-short"], topic.get("data-search", ""),
                    topic.get("data-fields", ""), *topic.stripped_strings]
            search_index.append(dict(page=titles["flow"], title=title,
                                     url="flow.html#" + topic["id"], text=" ".join(keys)))
            detail = lesson.new_tag("div", attrs={"class": "deeper"})
            heading = lesson.new_tag("h2")
            heading.string = "AstraFit implementation"
            detail.append(heading)
            for block in topic.select(":scope > .technical, :scope > .explain"):
                detail.append(block.extract())
            trace, rule = topic["data-trace"], topic["data-rule"]
            assert doc.select_one(f".stages > #{trace}")
            links = lesson.new_tag("div", attrs={"class": "further"})
            for href, label in [(f"options.html#stage-{trace}", "Options & defaults"),
                                (f"decisions.html#{rule}", "Automatic decisions"),
                                ("#" + trace, "Walk through the code")]:
                link = lesson.new_tag("a", href=href)
                link.string = label
                links.append(link)
            detail.append(links)
            replay = topic.select_one(".reproduce")
            if replay:
                replay.insert_before(detail)
            else:
                topic.append(detail)
        return str(lesson) + str(doc)
    return str(doc)


sources = {"GUIDE.md": "guide", "benchmarks/README.md": "benchmarks"}
for path in sorted((lib / "docs").glob("*.md")):
    sources[path.relative_to(lib).as_posix()] = path.stem
if (lib / "CHANGELOG.md").is_file():
    sources["CHANGELOG.md"] = "changelog"
assert len(set(sources.values())) == len(sources) and not {"index", "builder", *inside}.intersection(sources.values())

titles = {
    AGENT_SLUG: "AstraFit for AI agents",
    "guide": "User guide",
    "api": "API reference",
    "method": "Statistical method",
    "index": "Overview",
    "builder": "Fit builder",
    "flow": "Interactive guide",
    "options": inside["options"],
    "decisions": inside["decisions"],
    "changelog": "Changelog",
}
for source, slug in sources.items():
    heading = re.search(r"^# (.+)$", (lib / source).read_text(encoding="utf8"), re.M)
    titles.setdefault(slug, heading[1].strip() if heading else slug.capitalize())


def resolve_links(doc, source):
    """Map Markdown-relative references and copy linked resources for local use."""
    for tag in doc.select("a[href],img[src]"):
        key = "href" if tag.name == "a" else "src"
        url = urlsplit(tag[key])
        if url.scheme or url.netloc or not url.path:
            continue
        path = posixpath.normpath(posixpath.join(posixpath.dirname(source), unquote(url.path)))
        if path in sources:
            local = sources[path] + ".html"
        elif path in ("builder.html", "website/dist/builder.html", "website", "website/README.md"):
            local = "builder.html"
        elif path in ("index.html", "website/dist/index.html"):
            local = "index.html"
            url = url._replace(fragment=url.fragment or "top")
        elif path == "flow.html":
            local = path
        elif path == "benchmarks":
            local = "benchmarks.html"
        elif path == "docs/assets/astrafit-walkthrough.mp4":
            local = path
        elif path == "docs":
            local = "guide.html"
        elif path in ("LICENSE", "CITATION.cff"):
            local = path
        else:
            resource = PurePosixPath(path)
            if (
                resource.is_absolute()
                or ".." in resource.parts
                or resource.parts[0] not in ("examples", "benchmarks", "tests", "docs")
                or resource.suffix not in (".py", ".json", ".csv", ".ipynb", ".svg", ".png")
            ):
                raise ValueError(f"Unsupported site reference in {source}: {tag[key]}")
            origin = (lib / path).resolve()
            if not origin.is_relative_to(lib) or not origin.is_file():
                raise ValueError(f"Missing site resource in {source}: {tag[key]}")
            (out / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, out / path)
            if key == "href":
                tag["download"] = ""
            local = path
        tag[key] = url._replace(path=local).geturl()


def rewrite_notebook_links(path):
    """Retarget only Markdown cells in the distributed copy of an example."""
    notebook = json.loads(path.read_text(encoding="utf8"))
    folder = path.parent.relative_to(out).as_posix()
    # Inline links, reference definitions and HTML links. Only the path is
    # changed, leaving query strings, anchors, optional titles and labels intact.
    destination = re.compile(
        r"""(\]\(\s*<?|^[ \t]{0,3}\[[^\]\n]+\]:[ \t]*<?|\b(?:href|src)\s*=\s*["'])"""
        r"""([^\s<>"'?#)]+\.md)(?=[\s>"'?#)]|$)""",
        re.MULTILINE | re.IGNORECASE,
    )

    def relative_link(match):
        source = posixpath.normpath(posixpath.join(folder, unquote(match[2])))
        if source not in sources:
            return match[0]
        return match[1] + posixpath.relpath(sources[source] + ".html", folder)

    for cell in notebook["cells"]:
        if cell["cell_type"] == "markdown":
            source = cell["source"]
            text = destination.sub(relative_link, "".join(source))
            cell["source"] = text.splitlines(keepends=True) if isinstance(source, list) else text
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf8")


def legacy_builder_redirect():
    """Keep the published PyPI links and saved Fit Builder configurations working."""
    sections = [s["url"].split("#")[1] for s in search_index if s["url"].startswith("builder.html#")]
    assert sections, "Build the Fit Builder search entries before the homepage"
    return f"""<script id="legacy-builder">
(() => {{
  const sections = {json.dumps(sections)};
  function route() {{
    const {{protocol, pathname, search, hash}} = location;
    const explicit = (protocol === "http:" || protocol === "https:") && pathname.endsWith("/index.html");
    if ((explicit && !hash) || sections.includes(hash.slice(1)) || /^#(guided|preview)([?]|$)/.test(hash)) {{
      location.replace("builder.html" + search + hash);
    }}
  }}
  route();
  window.addEventListener("hashchange", route);
}})();
</script>"""


def agent_page():
    doc = BeautifulSoup(generate_agent_docs(lib, out), "html.parser")
    index_page(doc.main, AGENT_SLUG, titles[AGENT_SLUG])
    add_copy_buttons(doc)
    color_python(doc)
    links = "".join(f'<a href="#{h["id"]}">{escape(h.get_text())}</a>' for h in doc.select("h2"))
    return f"""<main class="agent-guide docs">
<aside aria-label="Agent guide sections"><div class="chapter-line">On this page</div>{links}</aside>
<article><div class="chapter-line"><span>Agent guide</span><span>Python · AstraFit {escape(version)}</span></div>
{doc.main.decode_contents()}</article></main>"""


routes = [*sources.items(), (None, "builder"), (None, "index"), *((None, slug) for slug in inside),
          (None, AGENT_SLUG)]
for source, slug in routes:
    title = titles[slug]
    extra = ""
    redirect = ""
    body_attrs = ""
    if slug == AGENT_SLUG:
        body = agent_page()
    elif slug in inside:
        body = build_inside(slug)
        extra = '<link rel="stylesheet" href="inside.css">'
        if slug == "flow":
            extra += '<link rel="stylesheet" href="flow.css"><script defer src="fit-example.js"></script>'
            extra += ('<link rel="stylesheet" href="learn.css"><script defer src="lesson-data.js"></script>'
                      '<script defer src="guide-config.js"></script><script defer src="settings.js"></script>'
                      '<script defer src="experiments.js"></script><script defer src="lessons.js"></script>'
                      '<script defer src="measurement.js"></script><script defer src="inference.js"></script>'
                      '<script defer src="results.js"></script>'
                      '<link rel="stylesheet" href="measurement.css"><link rel="stylesheet" href="limits.css">'
                      '<script defer src="limits.js"></script><script defer src="topic-examples.js"></script>'
                      '<script defer src="learn.js"></script>')
        elif slug == "decisions":
            extra += '<script defer src="routes.js"></script>'
        extra += f'<script defer src="{slug}.js"></script>'
    elif slug == "builder":
        body = (here / "builder.html").read_text(encoding="utf8")
        index_page(BeautifulSoup(body, "html.parser"), slug, title)
    elif slug == "index":
        redirect = legacy_builder_redirect()
        body_attrs = ' class="home" id="top"'
        body = (here / "home.html").read_text(encoding="utf8")
        body = body.replace("{{version}}", escape(version)).replace("{{measurement}}", measurement(here))
        if not (lib / "docs/assets/astrafit-walkthrough.mp4").is_file():
            # Keep the remaining fragment, including MathML and code, byte for byte.
            for tag, name in (("button", "watch"), ("dialog", "film")):
                body = re.sub(fr'<{tag}\b[^>]*\bid="{name}"[^>]*>.*?</{tag}>', "", body, flags=re.S)
        search_index.extend([
            dict(page=title, title="AstraFit homepage", url="index.html#top", text="Overview and highlights"),
            dict(page=title, title="Your first fit", url="index.html#examples", text="Python example and fit results"),
        ])
    else:
        md = (lib / source).read_text(encoding="utf8")
        if slug == "guide":
            md = re.sub(r'^\s*<p align="center">.*?</p>\s*', "", md, flags=re.S)
            md = re.sub(r"^### Contents\s+.*?(?=^## )", "", md, flags=re.M | re.S)
            md = "# User guide\n\n" + md
            md = md.replace("[Back to contents](#contents)", "")
            md = md.replace("GitHub’s **Cite this repository** button uses the metadata in", "See")
        md = md.replace(r"{\cal N}", r"\mathcal{N}")
        html = subprocess.run(
            [
                pandoc,
                "--from=markdown+pipe_tables+tex_math_dollars+raw_html",
                "-t",
                "html5",
                "--mathml",
                "--wrap=none",
                "--no-highlight",
            ],
            input=md.encode(),
            stdout=subprocess.PIPE,
            check=True,
        ).stdout.decode()
        doc = BeautifulSoup(html.replace("\r\n", "\n"), "html.parser")
        resolve_links(doc, source)
        if slug == "guide":
            # Replace the guide's direct link with an accessible offline player.
            clip = Path("docs/assets/astrafit-walkthrough.mp4")
            link = doc.find("a", href=clip.as_posix())
            if link:
                link["href"] = "#walkthrough"
                link.string = "Watch the walkthrough (40 s)"
                link.parent["class"] = "guide-files"
            if (lib / clip).is_file():
                (out / clip).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(lib / clip, out / clip)
                player = BeautifulSoup(
                    '<details id="walkthrough"><summary>Video walkthrough</summary>'
                    f'<video controls playsinline preload="metadata" src="{clip.as_posix()}" '
                    'aria-label="AstraFit nonlinear regression walkthrough"></video></details>',
                    "html.parser",
                )
                doc.find("h2").insert_before(player.details)
            elif link:
                link.decompose()
        index_page(doc, slug, title)
        add_copy_buttons(doc)
        for tag in doc.find_all("table"):
            tag.wrap(doc.new_tag("div", attrs={"class": "table-scroll"}))
            # Narrow reference tables read as labeled rows on phones.
            headings = [th.get_text(" ", strip=True) for th in tag.select("thead th")]
            if len(headings) in (2, 3) and tag.tbody:
                tag["class"] = [*tag.get("class", []), "stack-on-phone"]
                for row in tag.tbody.find_all("tr"):
                    for cell, label in zip(row.find_all("td"), headings):
                        cell["data-label"] = label
                        value = doc.new_tag("div")
                        for item in list(cell.contents):
                            value.append(item.extract())
                        cell.append(value)
        body = reading_page(slug, doc, sources.values())
    extra += '<link rel="stylesheet" href="theme.css">'
    if slug == "index":
        extra += '<link rel="stylesheet" href="home.css"><script defer src="home.js"></script>'
    elif slug == "builder":
        extra += '<link rel="stylesheet" href="builder.css"><script defer src="builder-ui.js"></script>'
    elif slug in inside:
        extra += '<link rel="stylesheet" href="chapters.css">'
    active = "flow" if slug in inside else slug
    if source and slug not in ("api", "method"):
        active = "guide"
    target = "index.html#top" if active == "index" else active + ".html"
    top = header.replace(f'<a href="{target}"', f'<a aria-current="page" href="{target}"', 1)
    prefix = "../" if slug == AGENT_SLUG else ""
    if prefix:
        top = re.sub(r'(href|src)="(?!https?:|#)', rf'\1="{prefix}', top)
        extra = extra.replace('href="', f'href="{prefix}')
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{metadata(slug, project)}
{redirect}<link rel="icon" href="{prefix}astrafit.svg"><link rel="stylesheet" href="{prefix}style.css">
<script defer src="{prefix}search-index.js"></script><script defer src="{prefix}docs.js"></script>{extra}
</head><body{body_attrs}>{top}{body}</body></html>"""
    (out / (slug + ".html")).write_text(page, encoding="utf8", newline="\n")
    print(slug, len(page))

write_sitemap(out, [slug for _, slug in routes])
# Guide links can recopy examples during rendering. Rewrite only after all copies.
rewrite_notebook_links(out / "examples" / "getting_started.ipynb")

(out / "search-index.js").write_text(
    "const astraSections = " + json.dumps(search_index, ensure_ascii=False, indent=2) + ";\n",
    encoding="utf8",
    newline="\n",
)
print(len(search_index), "searchable sections")
