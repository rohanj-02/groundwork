"""Shared fixtures and the test tiers.

Tiers (see tests/README.md):
  fast   pytest -m "not data and not slow"      synthetic runners only, no files outside the repo's src/
  data   pytest -m data                         real cached pose files, clips and Fukuchi 2017 (skips if absent)
  llm    pytest --run-llm -m llm                needs a live Ollama server (or GAITCOACH_RUN_LLM=1)
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
DATA = REPO / "data"
# Cached MediaPipe pose for the four Arellano 2015 clips: data/cache/ (written by the app, gitignored) when it
# holds them, else the copies committed under tests/fixtures/pose/, so a fresh clone runs the real-clip tests.
FIXTURE_POSE = TESTS / "fixtures" / "pose"
CACHE = DATA / "cache" if (DATA / "cache" / "s003.npz").exists() else FIXTURE_POSE
CLIPS = DATA / "clips"
FUKUCHI = DATA / "fukuchi2017"
GOLDEN = TESTS / "golden"

if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))


def pytest_addoption(parser):
    parser.addoption("--run-llm", action="store_true", default=False,
                     help="run tests marked llm (need a live Ollama server on 127.0.0.1:11434)")
    parser.addoption("--llm-model", default=os.environ.get("GAITCOACH_LLM_MODEL", "llama3.1:8b"),
                     help="Ollama model used by llm tests")


def _llm_enabled(config) -> bool:
    return bool(config.getoption("--run-llm")) or os.environ.get("GAITCOACH_RUN_LLM", "") not in ("", "0")


def pytest_collection_modifyitems(config, items):
    if _llm_enabled(config):
        return
    skip = pytest.mark.skip(reason="needs a live Ollama server: pass --run-llm or set GAITCOACH_RUN_LLM=1")
    for item in items:
        if "llm" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _quiet_numpy_warnings():
    """nanmedian/nanmean over all-NaN slices is expected on refused clips; keep the output readable."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="(All-NaN|Mean of empty|invalid value|Degrees of freedom)")
        yield


@pytest.fixture(scope="session")
def rule():
    from gaitcoach.verdict import load_rule
    return load_rule("overstride")


@pytest.fixture(scope="session")
def llm_model(request):
    return request.config.getoption("--llm-model")


def need(path: Path) -> Path:
    """Skip the calling test when a data file is not on disk."""
    if not path.exists():
        pytest.skip(f"data not on disk: {path.relative_to(REPO)}")
    return path
