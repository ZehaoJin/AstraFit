"""Public page identities, link previews and sitemap for the Pages project."""
from html import escape
import json
from xml.etree import ElementTree as ET

from agent_docs import REPO, SITE

AGENT_SLUG = "for-agents/index"
PAGES = {
    "index": (
        "AstraFit — Python Regression with Measurement Errors and Intrinsic Scatter",
        "AstraFit is a Python package for errors-in-variables regression. Fit linear and nonlinear equations with multiple predictors, measurement errors and intrinsic scatter."),
    "guide": (
        "Fit your first regression model in Python",
        "Install AstraFit, load measurement errors from a CSV, fit a nonlinear model, interpret the fit summary and predict a new observation."),
    "flow": (
        "Interactive guide to measurement errors and regression",
        "Explore the effects of uncertainty and intrinsic scatter, follow one observation through a fit, and send your settings to Fit Builder."),
    "builder": (
        "Fit Builder for Python regression",
        "Enter a regression equation, specify measurement errors, set bounds and copy a Python script to fit your CSV locally with AstraFit."),
    "api": (
        "Python API for errors-in-variables regression",
        "Look up AstraFit Python functions, model arguments, result attributes, prediction methods and equation comparison tools."),
    "method": (
        "Statistical model for measurement error and intrinsic scatter",
        "Understand how AstraFit models uncertain predictors, measurement errors and intrinsic scatter with a likelihood integrated over true predictor values."),
    "observation": (
        "Symmetric, asymmetric and correlated measurement errors",
        "Prepare a table for regression with error bars on both axes, exact predictors, correlated measurements and upper or lower limits on the response."),
    "domains": (
        "Regression equations and physical constraints",
        "Write nonlinear equations, bound coefficients and restrict true predictor values with intervals, excluded gaps or a user-defined domain."),
    "comparison": (
        "Model comparison and refitting PySR equations",
        "Compare candidate equations with AIC, BIC, held-out scores or a custom criterion. Inspect failed fits and evaluate PySR candidates on common data."),
    "adaptive": (
        "Numerical integration for nonlinear regression",
        "Choose an integration method for noisy predictors and check numerical accuracy by comparing grids and refitting with AstraFit."),
    "sampling": (
        "Bootstrap and posterior intervals for regression",
        "Estimate parameter uncertainty with bootstrap refits and posterior samples. Inspect chain diagnostics and construct prediction intervals."),
    "scatter-priors": (
        "Choosing priors for intrinsic scatter",
        "Calibrate a prior for intrinsic scatter and check whether estimates of weak scatter are sensitive to the prior or interval method."),
    "validation": (
        "Validating regression fits on simulated data",
        "Review simulations for checking AstraFit regression estimates and learn how to interpret recovery and interval coverage under specific assumptions."),
    "extended": (
        "Parameter recovery and interval coverage",
        "Examine simulation results for parameter recovery and uncertainty intervals, including the assumptions behind each experiment."),
    "linear_reference": (
        "Weak intrinsic scatter in linear regression",
        "Review linear regression simulations where intrinsic scatter is small compared with the measurement error, including the limits of interval estimates."),
    "benchmarks": (
        "Regression benchmarks and reproducibility",
        "Find the AstraFit benchmark designs, scripts and results. Check sample sizes, error assumptions and limitations before applying a result to your data."),
    "options": (
        "Python fit options and defaults",
        "Search AstraFit parameters, defaults and result fields. Compare the Python API with the choices in the example and Fit Builder."),
    "decisions": (
        "How AstraFit chooses fitting methods",
        "Explore how measurement errors, physical constraints and model settings affect numerical integration, initialization and fit diagnostics."),
    "changelog": (
        "AstraFit release notes and version history",
        "Review AstraFit releases, changes to regression methods, Python API updates, fixes and compatibility notes."),
    AGENT_SLUG: (
        "AstraFit for AI agents and coding assistants",
        "Choose a regression method, install the AstraFit skill, run a reproducible CPU check and read the Python API in Markdown or the capabilities in JSON."),
}


def canonical(slug):
    return SITE + {"index": "", AGENT_SLUG: "for-agents/"}.get(slug, slug + ".html")


def metadata(slug, project):
    title, description = PAGES[slug]
    if "AstraFit" not in title:
        title += " · AstraFit"
    url = canonical(slug)
    image = SITE + "social.png"
    tags = [
        f'<title>{escape(title)}</title>',
        f'<meta name="description" content="{escape(description)}">',
        f'<link rel="canonical" href="{url}">',
        f'<link rel="sitemap" type="application/xml" href="{SITE}sitemap.xml">',
        f'<link rel="alternate" type="text/plain" title="AstraFit documentation index" href="{SITE}llms.txt">',
        '<meta name="twitter:card" content="summary_large_image">',
    ]
    for field, value in {
        "type": "website", "site_name": "AstraFit", "title": title, "description": description,
        "url": url, "image": image, "image:width": "1200", "image:height": "630",
        "image:alt": "AstraFit regression with measurement errors and intrinsic scatter",
    }.items():
        tags.append(f'<meta property="og:{field}" content="{escape(value)}">')
    if slug == "index":
        # Public Bing Webmaster Tools ownership marker for this project prefix.
        tags.append('<meta name="msvalidate.01" content="402709B4BFEB812A060B880D137EBDC6">')
        package = "https://pypi.org/project/astrafit/"
        app = {
            "@type": "SoftwareApplication", "@id": SITE + "#software", "url": SITE,
            "name": "AstraFit", "description": description, "image": image,
            "applicationCategory": "ScienceApplication", "softwareVersion": project["version"],
            "softwareRequirements": "Python " + project["requires-python"],
            "license": "https://spdx.org/licenses/" + project["license"] + ".html",
            "author": [{"@type": "Person", "name": a["name"]} for a in project["authors"]],
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD", "url": package},
            "downloadUrl": package, "sameAs": [package, REPO],
        }
        code = {
            "@type": "SoftwareSourceCode", "@id": SITE + "#source", "name": "AstraFit",
            "codeRepository": REPO, "programmingLanguage": "Python",
            "targetProduct": {"@id": app["@id"]}, "license": app["license"],
        }
        schema = json.dumps({"@context": "https://schema.org", "@graph": [app, code]},
                            ensure_ascii=False).replace("<", r"\u003c")
        tags.append(f'<script type="application/ld+json">{schema}</script>')
    return "\n".join(tags)


def write_sitemap(out, slugs):
    if set(slugs) != set(PAGES):
        raise ValueError(f"Review page metadata for {set(slugs) ^ set(PAGES)}")
    root = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for slug in PAGES:
        ET.SubElement(ET.SubElement(root, "url"), "loc").text = canonical(slug)
    ET.indent(root)
    ET.ElementTree(root).write(out / "sitemap.xml", encoding="utf-8", xml_declaration=True)
