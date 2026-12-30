# Contributing to AstraFit

For a fitting question, share a small synthetic example, your equation,
measurement error conventions, package version, device and relevant
diagnostics. Describe the expected result and what you observed. Keep
unpublished observations, fitted checkpoints and access credentials private.
See [security reporting](SECURITY.md) for sensitive issues.

## Run the tests

Use a clean virtual environment from the repository root.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

CUDA tests skip when no supported GPU is available. Report the device,
Python and PyTorch versions with any numerical discrepancy. Include a
fixed-seed regression test when changing a statistical calculation.
For changes to estimation or scoring, explain the estimand, the
assumptions and how you checked the result against an independent
calculation. See the [benchmark guide](benchmarks/README.md).

## Update the user experience

If you change an option, update its API documentation, relevant examples
and Fit Builder behavior together. Follow the [website build instructions](website/README.md#maintenance)
and check the generated Python. Keep local builds and exploratory output
outside version control. Run notebooks from a fresh kernel and remove
local paths from saved output.

Edit `README.md` and run `python packaging/make_pypi.py` to refresh the
PyPI description. If a display equation changes, review its alt text in
the script and run `python packaging/make_pypi.py --render` with Matplotlib
3.10.0. Commit the updated description, images and checksums together.
Run `python packaging/make_pypi.py --check` to verify they are in sync.
For a new release, set `RELEASE_TAG` in the generator to the distribution
tag before regenerating the description. PyPI images and source links
use that tag so they continue to match the published version.

Describe the change, tests and remaining limitations in your pull request.
Contributions are distributed under the [MIT license](LICENSE).
