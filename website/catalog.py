"""Generate the options index from the local API, without importing Torch."""
import ast
from copy import deepcopy
from html import escape
import re

from api_notes import API, OUTPUTS
from fit_notes import FIT


STAGES = {
    "measurements": ("Measurements", "api.html#inputs"),
    "equation": ("Equation", "api.html#specify-and-fit-an-equation"),
    "predictors": ("True predictors", "domains.html#physical-support-for-true-predictors"),
    "likelihood": ("Row likelihood", "method.html#integration"),
    "optimizer": ("Parameter updates", "method.html#estimation-and-local-errors"),
    "results": ("Fit result", "api.html#results"),
    "predict": ("Prediction", "api.html#results"),
    "intervals": ("Uncertainty", "sampling.html"),
    "compare": ("Comparison", "api.html#search-archives-ranking-and-validation"),
}


def check_names(label, documented, source):
    missing = set(source) - set(documented)
    stale = set(documented) - set(source)
    if missing or stale:
        raise ValueError(f"{label} missing {sorted(missing)}, stale {sorted(stale)}")


def member(node, name):
    return next(n for n in node.body if getattr(n, "name", None) == name)


def fields(node):
    return [n for n in node.body if isinstance(n, ast.AnnAssign)]


def default_text(value):
    if isinstance(value, ast.Call) and ast.unparse(value) == "field(default_factory=dict)":
        return "{}"
    return ast.unparse(value)


def fit_defaults(source):
    """Combine the explicit signature, forwarded keywords and the Options dataclass."""
    model = source("model")[0]
    cls = member(model, "Model")
    opts = member(source("inference")[0], "Options")
    values = {f.target.id: (default_text(f.value), "inference", f.lineno) for f in fields(opts)}
    for fn in (member(cls, "_prepare"), member(cls, "fit"), member(model, "fit")):
        args = fn.args
        pairs = list(zip(reversed(args.args), reversed(args.defaults)))
        pairs.extend(zip(args.kwonlyargs, args.kw_defaults))
        for arg, default in pairs:
            values[arg.arg] = (default_text(default), "model", arg.lineno)
    # strict_names is popped before Options is constructed.
    args = member(cls, "__init__").args
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if arg.arg == "strict_names":
            values[arg.arg] = (default_text(default), "model", arg.lineno)
    return values


def api_inventory(source):
    init = source("__init__")[0]
    exports = next(ast.literal_eval(n.value) for n in init.body
                   if isinstance(n, ast.Assign) and n.targets[0].id == "__all__")
    modules = {name.name: n.module for n in init.body if isinstance(n, ast.ImportFrom)
               for name in n.names}
    public, attributes = {}, {}
    for name in exports:
        module = modules[name]
        tree = source(module)[0]
        alias = next((n.value.id for n in tree.body if isinstance(n, ast.Assign)
                      and isinstance(n.value, ast.Name) and isinstance(n.targets[0], ast.Name)
                      and n.targets[0].id == name), name)
        obj = member(tree, alias)
        public[name] = (module, obj)
        if not isinstance(obj, ast.ClassDef):
            continue
        attrs = {f.target.id for f in fields(obj)}
        for fn in obj.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            if not fn.name.startswith("_"):
                public[name + "." + fn.name] = (module, fn)
            if fn.name == "__init__":
                attrs.update(n.attr for n in ast.walk(fn)
                             if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                             and isinstance(n.value, ast.Name) and n.value.id == "self"
                             and not n.attr.startswith("_"))
        if attrs:
            attributes[name] = attrs
    return public, attributes


def signature(obj, name):
    """Show class constructors, keyword-only arguments and property access accurately."""
    label = ("af." if "." not in name else "") + name
    if isinstance(obj, ast.ClassDef):
        if any(ast.unparse(base) == "UserWarning" for base in obj.bases):
            return label
        if fields(obj):
            args = ", ".join(f.target.id + ("=" + default_text(f.value) if f.value else "")
                             for f in fields(obj))
            return f"{label}({args})"
        obj = member(obj, "__init__")
    if any(ast.unparse(d) == "property" for d in obj.decorator_list):
        return label
    args = deepcopy(obj.args)
    if args.args and args.args[0].arg in ("self", "cls"):
        args.args.pop(0)
    for a in args.args + args.kwonlyargs:
        a.annotation = None
    text = ast.unparse(args).replace("=SCATTER", "='intrinsic_scatter'")
    return f"{label}({text})"


def inline(text):
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escape(text))


def identifier(name):
    return name.lower().replace(".", "-").replace("_", "-")


def build_catalog(source, index):
    index.append(dict(page="Options & defaults", title="Fit arguments and default choices",
                      url="options.html#stage-all",
                      text="Find every af.fit keyword, Python API signature, output field and automatic default."))
    index.append(dict(page="Options & defaults", title="Compare the Python defaults and builder preset",
                      url="options.html#compare-defaults",
                      text="Walkthrough fit vs Python defaults and generated script. Coefficients, strict names, bounds, physical constraints, scatter prior and quadrature."))
    defaults = fit_defaults(source)
    public, attributes = api_inventory(source)
    check_names("af.fit keywords", FIT, defaults)
    check_names("Public API", API, public)
    check_names("Public data objects", OUTPUTS, attributes)
    entries = []

    def add(kind, stage, name, label, summary, body, search_text, *, default=None):
        section, guide = STAGES[stage]
        key = kind + "-" + identifier(name)
        index.append(dict(page="Options & defaults", title=label,
                          url="options.html#" + key,
                          text=" ".join((section + " " + search_text).split())))
        if default is not None:
            line = (f'<code>{escape(name)}</code><code class="literal" aria-label="Default {escape(default)}">{escape(default)}</code>'
                    f'<span>{inline(summary)}</span>')
        else:
            line = f'<code>{escape(label)}</code><span>{inline(summary)}</span>'
        links = (f'<a href="flow.html#{stage}">{section} walkthrough</a>'
                 f'<a href="{guide}">Guide</a><a href="#{key}">Permalink</a>')
        entries.append((kind, stage,
                        f'<details class="entry {kind}" id="{key}" data-stage="{stage}">'
                        f'<summary>{line}</summary><div class="entry-body">{body}'
                        f'<div class="entry-links">{links}</div></div></details>'))

    for name, (stage, summary, notes, example) in FIT.items():
        default, module, number = defaults[name]
        parsed = ast.parse(f"fit({example})").body[0].value
        if len(parsed.keywords) != 1 or parsed.keywords[0].arg != name:
            raise ValueError(f"Wrong example for {name}")
        body = (f'<p>{inline(notes)}</p><div class="example-line">Example argument '
                f'<code>{escape(example)}</code></div>'
                f'<small>Default from astrafit/{module}.py · L{number}</small>')
        add("fit", stage, name, name, summary, body,
            f"{name} default {default} {summary} {notes} {example}", default=default)

    for name, (stage, summary, notes) in API.items():
        module, obj = public[name]
        sig = signature(obj, name)
        if isinstance(obj, ast.ClassDef):
            if fields(obj):
                first, last = obj.lineno, fields(obj)[-1].end_lineno
            elif any(ast.unparse(base) == "UserWarning" for base in obj.bases):
                first, last = obj.lineno, obj.end_lineno
            else:
                obj = member(obj, "__init__")
                first, last = obj.lineno, obj.end_lineno
        else:
            first = min([obj.lineno] + [d.lineno for d in obj.decorator_list])
            last = obj.end_lineno
        code = "\n".join(source(module)[1][first-1:last])
        body = (f'<code class="signature">{escape(sig)}</code><p>{inline(notes)}</p>'
                f'<details class="declaration"><summary>Source · {module}.py L{first}–{last}</summary>'
                f'<pre class="python"><code>{escape(code)}</code></pre></details>')
        label = sig.split("(")[0]
        add("api", stage, name, label, summary, body, f"{sig} {summary} {notes}")

    for cls, groups in OUTPUTS.items():
        names = [name for _, attrs, _ in groups for name in attrs.split()]
        check_names(cls + " attributes", names, attributes[cls])
        if len(names) != len(set(names)):
            raise ValueError(f"Repeated field on {cls}")
        for stage, attrs, text in groups:
            label = cls + "." + attrs.split()[0]
            names = ", ".join(attrs.split())
            body = f'<p>{inline(text)}</p><a href="#api-{identifier(cls)}">About {cls}</a>'
            add("fields", stage, label, cls, names, body, f"{cls} {names} {text}")
            index[-1]["title"] = label

    parts = []
    for kind, title in (("fit", "Fit arguments"), ("api", "Python API"), ("fields", "Attributes")):
        header = '<div class="key-head"><span>Argument</span><span>Default</span><span>Effect</span></div>' if kind == "fit" else ""
        content = "".join(html for stage in STAGES for k, s, html in entries
                          if k == kind and s == stage)
        parts.append(f'<section data-kind="{kind}"><h2>{title}</h2>{header}{content}</section>')
    filters = "".join(f'<a id="stage-{key}" href="#stage-{key}" data-filter="{key}">'
                      f'{label}<span></span></a>' for key, (label, _) in STAGES.items())
    return filters, "".join(parts)
