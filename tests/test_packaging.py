"""Files the package needs at run time must be tracked by git, not swallowed by an ignore rule.

A broad `data/` pattern once ignored src/gaitcoach/data/, so a fresh clone had no reference tables and most of the
suite failed with FileNotFoundError.
"""
from __future__ import annotations

import shutil
import subprocess

import pytest

from conftest import REPO

PACKAGE_FILES = sorted((REPO / "src" / "gaitcoach" / "data").glob("*.json")) + \
    sorted((REPO / "src" / "gaitcoach" / "rules").glob("*.yaml"))


def _in_git_work_tree() -> bool:
    if shutil.which("git") is None:
        return False
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == "true"


def test_reference_tables_exist():
    names = {p.name for p in PACKAGE_FILES}
    assert {"reference_ric2024.json", "reference_fukuchi2017.json", "overstride.yaml"} <= names


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=lambda p: p.name)
def test_package_data_is_not_gitignored(path):
    if not _in_git_work_tree():
        pytest.skip("not a git checkout")
    r = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(path.relative_to(REPO))])
    assert r.returncode == 1, f"{path.relative_to(REPO)} is ignored by .gitignore, so a fresh clone would not have it"
