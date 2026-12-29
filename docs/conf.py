"""Sphinx config

Run docs locally like:
```
uv run --group docs sphinx-autobuild docs docs/_build/html
```
"""

from importlib.metadata import version as _version
import re

project = "oersted"
author = "Ryan Etkins"
release = _version("oersted")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

exclude_patterns = ["_build", "notes", "about.md", "tests-and-*.md"]

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_heading_anchors = 3

napoleon_numpy_docstring = False
autodoc_preserve_defaults = True
autodoc_typehints = "description"
autodoc_member_order = "bysource"

html_theme = "alabaster"
html_theme_options = {"sidebar_collapse": False}


def _escape_units(app, what, name, obj, options, lines):
    """Stop reST from reading a leading "(m)" or "(T)" as a lettered list"""
    for i, line in enumerate(lines):
        lines[i] = re.sub(r"^(\s*(?:\w+: )?)\(([A-Za-z])\) ", r"\1\\(\2) ", line)


def setup(app):
    app.connect("autodoc-process-docstring", _escape_units, priority=400)
