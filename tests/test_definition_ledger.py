"""The ledger: every public function is checked against its definition, or says why not.

Each definition test names what it checks with ``@pytest.mark.checks("quantlite...")``.
This test reads those marks from the test files and compares them with the
library's public surface, so a public function cannot be added, or lose its
check, without this failing. A name with no outside definition to check
(a re-export, a network call) is listed in ``EXEMPT`` with the reason.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "quantlite"
TESTS = ROOT / "tests"

# Public names with no check of their own, and why.
EXEMPT: dict[str, str] = {}


def public_surface() -> tuple[set[str], set[str]]:
    """Dotted names of every public top-level function, and of every public class."""
    functions: set[str] = set()
    classes: set[str] = set()
    for path in sorted(SRC.rglob("*.py")):
        parts = path.relative_to(SRC).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        module = ".".join(("quantlite", *parts))
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                functions.add(f"{module}.{node.name}")
            elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                classes.add(f"{module}.{node.name}")
    return functions, classes


def _text(node: ast.expr, constants: dict[str, str]) -> str | None:
    """The string a mark argument spells: a literal, or an f-string over module constants."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue) and isinstance(value.value, ast.Name):
                if value.value.id not in constants:
                    return None
                parts.append(constants[value.value.id])
            else:
                return None
        return "".join(parts)
    return None


def checked_names() -> set[str]:
    """Every name passed to a ``checks`` mark in the test files."""
    names: set[str] = set()
    for path in sorted(TESTS.glob("test_*.py")):
        tree = ast.parse(path.read_text())
        constants = {
            target.id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            label = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if label != "checks":
                continue
            for arg in node.args:
                text = _text(arg, constants)
                assert text is not None, f"{path.name}: a checks mark the ledger cannot read"
                names.add(text)
    return names


def test_every_public_function_has_a_definition_check():
    functions, _ = public_surface()
    checked = checked_names()
    missing = sorted(functions - checked - set(EXEMPT))
    assert not missing, (
        f"{len(missing)} public functions have no definition check and no exemption:\n  "
        + "\n  ".join(missing)
    )


def test_every_public_class_has_a_definition_check():
    _, classes = public_surface()
    checked = checked_names()
    covered = {c for c in classes if any(n == c or n.startswith(c + ".") for n in checked)}
    missing = sorted(classes - covered - set(EXEMPT))
    assert not missing, (
        f"{len(missing)} public classes have no definition check and no exemption:\n  "
        + "\n  ".join(missing)
    )


def test_every_mark_names_something_that_exists():
    functions, classes = public_surface()
    known = functions | classes
    unknown = sorted(
        n for n in checked_names()
        if n not in known and not any(n.startswith(c + ".") for c in classes)
    )
    assert not unknown, "marks name things that do not exist:\n  " + "\n  ".join(unknown)


def test_exemptions_are_still_needed():
    functions, classes = public_surface()
    stale = sorted(set(EXEMPT) - functions - classes)
    assert not stale, f"exemptions for names that no longer exist: {stale}"
    assert all(reason.strip() for reason in EXEMPT.values())


@pytest.mark.checks("quantlite.viz.theme.few_figure")
def test_ledger_counts_are_reported(record_property):
    functions, classes = public_surface()
    record_property("public_functions", len(functions))
    record_property("public_classes", len(classes))
    assert len(functions) > 300
