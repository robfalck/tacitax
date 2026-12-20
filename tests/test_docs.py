"""Run the documentation's ``python`` blocks, and check its links."""

import re
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from tacitax import implicit

ROOT = Path(__file__).parents[1]
# The README links to files by full URL, so that the links also work on PyPI.
REPO = "https://github.com/robfalck/tacitax/blob/main/"
PAGES = [ROOT / "README.md", ROOT / "release_notes.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
SHOWN = re.compile(r"^( *)(\S.*?)  # => (.+)$", re.M)


def page_id(path):
    return path.stem


def anchors(path):
    """Heading anchors as GitHub makes them."""
    headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


def check(actual, expected):
    assert actual == expected


@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_examples_run(page, capsys):
    namespace = {"_check": check}
    # As for a reader, 64-bit numbers are off unless the page turns them on. JAX warns when it
    # cuts a 64-bit array down, which means a call was left outside the page's context manager.
    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.filterwarnings("error", message="Explicitly requested dtype")
        run_blocks(page, namespace)
    # Whatever the examples print is shown on the page. asdex prints U+22C5 for a zero, but Consolas
    # lacks it and the columns go out of line on GitHub, so the pages show U+00B7 instead.
    printed = capsys.readouterr().out.strip().replace("\u22c5", "\u00b7")
    assert printed in page.read_text(encoding="utf-8")


def run_blocks(page, namespace):
    for block in BLOCK.findall(page.read_text(encoding="utf-8")):
        # Turn ``expression  # => value`` into a check.
        code = SHOWN.sub(r"\1_check(\2, \3)", block)
        exec(compile(code, page.name, "exec"), namespace)


@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_links_resolve(page):
    text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.S | re.M)
    for target in re.findall(r"\]\(([^)]+)\)", text):
        base = page.parent
        if target.startswith(REPO):
            base, target = ROOT, target.removeprefix(REPO)
        elif target.startswith("http"):
            continue
        name, _, anchor = target.partition("#")
        path = (base / name) if name else page
        assert path.exists(), target
        assert not anchor or anchor in anchors(path), target


@pytest.mark.parametrize("mode", ["fwd", "rev"])
def test_documented_gmres_returns_nan_when_unconverged(mode):
    namespace = {"_check": check}
    with jax.enable_x64(False):
        run_blocks(ROOT / "docs" / "implicit-solves.md", namespace)

    def unchecked(matvec, b):
        return jax.scipy.sparse.linalg.gmres(matvec, b, tol=1e-12, atol=1e-12)[0]

    def product(linear_solver):
        # On a cyclic shift, restarted GMRES makes no progress.
        f = implicit(
            lambda x: jnp.roll(x, -1), lambda u, x: jnp.roll(u, 1) - x, linear_solver=linear_solver
        )
        x, v = jnp.ones(50), jnp.zeros(50).at[3].set(1.0)
        return jax.jvp(f, (x,), (v,))[1] if mode == "fwd" else jax.vjp(f, x)[1](v)[0]

    assert not jnp.allclose(product(unchecked), product(None))
    assert jnp.isfinite(product(unchecked)).all()
    assert jnp.isnan(product(namespace["gmres"])).all()
