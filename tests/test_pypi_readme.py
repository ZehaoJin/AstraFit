"""Check the published description against the GitHub README."""

from pathlib import Path
import subprocess
import sys


def test_pypi_readme_is_current():
    script = Path(__file__).resolve().parents[1] / "packaging" / "make_pypi.py"
    subprocess.run([sys.executable, str(script), "--check"], check=True)
