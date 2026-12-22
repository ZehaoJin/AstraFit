# AstraFit documentation preview

Follow the [build instructions](#maintenance), then open `website/dist/index.html` in a current browser. The static pages need no web server or network connection. The builder only formats text. It never reads a data file, evaluates an equation, or runs Python.

## Search and copy

Choose **Search docs** in the header or press `/` outside a text field. You can also use Ctrl+K or Cmd+K. Search all guides, the changelog and the builder by topic or function name. Use the arrow keys and Enter to open a section, or Esc to close the search. The **More guides** links connect each documentation page to the other topics.

Each Python and shell example has a **Copy code** button. It copies just the code and preserves indentation. If the browser denies clipboard access, the selected code can still be copied manually.

## Try the fit builder

1. Start from the notebook example or select **Blank equation**.
2. Enter the right-hand side with explicit multiplication and Python-style powers. Use **+ Predictor** or **+ Coefficient** to accept a suggested name or enter a custom identifier. Click a name in the table to rename all uses without losing its settings.
3. Check the response, predictor and coefficient roles. Choose error formats, predictor constraints, coefficient bounds, and fit options. The CSV path is part of the generated script. Set it relative to the directory where you will run Python.
4. **Copy raw** copies the right-hand side without quotes. **Copy LaTeX** copies the mean equation with the response and equals sign, without math delimiters. **Copy code** copies a Python script.

The generated script passes explicit coefficient names and `strict_names=True`. Leave **Fixed intrinsic scatter** empty to estimate it. Setting it to zero requires positive response errors on all rows. For robust scatter, provide both an outlier probability in (0, 1) and a width ratio greater than one. For censored data, enter the name of a column containing `detected`, `upper` or `lower`. Censored rows need symmetric response errors and every training split needs at least one detection.

With the sample data in this folder, set the path to `examples/synthetic_data.csv` if running from `dist`. For the example CSV downloaded separately, place it beside the script and run from that directory. Running any generated script requires a separate installation of AstraFit.

## Maintenance

Use Python 3.11 or newer for the website tools, with Beautiful Soup 4, Pandoc and Node.js. Set the `PANDOC` and `NODE` environment variables to the executable paths if needed. Run both commands from the AstraFit root.

```sh
python website/build_docs.py
python website/check_docs.py
```

Edit the builder markup in `website/builder.html`. Edit behavior, expression formatting, search and styles in `website/static/`. The build writes `website/dist/` using the root README, all `docs/*.md` pages and the changelog when present. It regenerates the search index, rewrites local links and includes examples, citation metadata, the license, and linked benchmark and test files. The builder uses native MathML and the pages can be opened directly from disk.

The checker validates local links, anchors, search results and code copies. It runs `check.cjs` with simulated controls and a mock clipboard, then parses the generated Python scripts. It does not execute any generated fits or deploy the site.
