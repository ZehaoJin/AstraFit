"""Navigation for the Markdown chapters. Keep link labels shorter than page titles."""
import io
import keyword
import tokenize
from html import escape

CHAPTERS = {
    "Getting started": [
        ("guide", "User guide"),
        ("observation", "Observational data"),
        ("domains", "Equations and domains"),
    ],
    "Fitting and inference": [
        ("method", "Statistical model"),
        ("adaptive", "Nonlinear integration"),
        ("scatter-priors", "Intrinsic scatter priors"),
        ("sampling", "Intervals and posteriors"),
        ("comparison", "Comparing equations"),
    ],
    "Reference": [
        ("api", "Python API"),
        ("options", "Options and defaults"),
        ("decisions", "Automatic decisions"),
        ("flow#measurements", "Code walkthrough"),
    ],
    "Validation": [
        ("validation", "Simulation validation"),
        ("extended", "Recovery and intervals"),
        ("linear_reference", "Weak scatter"),
        ("benchmarks", "Benchmarks"),
    ],
    "Project": [("changelog", "Release notes")],
}


def color_python(doc):
    """Add the same two ink colors as Fit Builder without changing copied text."""
    for code in doc.select("pre.python > code"):
        text = code.get_text()
        starts = [0]
        for line in text.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        pieces = []
        cursor = 0
        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type == tokenize.STRING:
                    kind = "literal"
                elif token.type == tokenize.COMMENT:
                    kind = "comment"
                elif token.type == tokenize.NAME and keyword.iskeyword(token.string):
                    kind = "keyword"
                else:
                    continue
                row, column = token.start
                start = starts[row-1] + column
                pieces.append(text[cursor:start])
                span = doc.new_tag("span", attrs={"class": kind})
                span.string = token.string
                pieces.append(span)
                cursor = start + len(token.string)
        except (tokenize.TokenError, IndentationError):
            continue  # An excerpt may be an incomplete statement.
        if pieces:
            code.clear()
            code.extend([*pieces, text[cursor:]])
            assert code.get_text() == text


def reading_page(slug, doc, sources):
    """Render both the site directory and an outline from the actual headings."""
    color_python(doc)
    groups = []
    sequence = []
    current = None
    for number, (group, entries) in enumerate(CHAPTERS.items(), 1):
        links = []
        for target, name in entries:
            page, _, section = target.partition("#")
            href = page + ".html" + ("#" + section if section else "")
            active = ' aria-current="page"' if target == slug else ""
            links.append(f'<a href="{href}"{active}>{escape(name)}</a>')
            if active:
                current = group
            if target in sources:
                sequence.append((target, name))
        groups.append(
            f'<section><h2><span>{number:02}</span> {escape(group)}</h2>{"".join(links)}</section>'
        )
    if set(sources) != {key for key, _ in sequence} or current is None:
        raise ValueError("Include every Markdown chapter in reading.CHAPTERS")
    index = next(i for i, (key, _) in enumerate(sequence) if key == slug)
    adjacent = []
    for i, label, direction in [(index - 1, "← Previous", "prev"), (index + 1, "Next →", "next")]:
        if 0 <= i < len(sequence):
            target, name = sequence[i]
            adjacent.append(
                f'<a rel="{direction}" href="{target}.html"><small>{label}</small>{escape(name)}</a>'
            )
    outline = []
    for heading in doc.select("h2[id], h3[id]"):
        # MathML annotations duplicate the visible equation in get_text().
        title = " ".join(s.strip() for s in heading.find_all(string=True) if s.parent.name != "annotation")
        outline.append(f'<a href="#{escape(heading["id"])}" class="to-{heading.name}">{escape(title)}</a>')

    return f"""<main class="docs">
<aside class="book" id="more-guides" aria-label="All chapters">
  <details open><summary>Documentation</summary>{"".join(groups)}</details>
</aside>
<aside class="outline" aria-label="Sections on this page">
  <details open><summary>On this page</summary>{"".join(outline)}</details>
</aside>
<article>
  <div class="chapter-line"><span>{escape(current)}</span><span>{index+1} of {len(sequence)}</span></div>
  {doc}
  <div class="neighbors">{"".join(adjacent)}</div>
</article>
</main>"""
