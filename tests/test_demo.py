"""Smoke test for scripts/demo.py: the no-download demo a newcomer runs first."""
from __future__ import annotations

import importlib.util
import json

from conftest import REPO

from gaitcoach.feedback import NOT_MEDICAL

_spec = importlib.util.spec_from_file_location("demo", REPO / "scripts" / "demo.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


def test_demo_writes_report(tmp_path, capsys):
    assert demo.main(["--out", str(tmp_path)]) == 0
    report = (tmp_path / "report.md").read_text()
    assert report.startswith("# Running form report")
    assert NOT_MEDICAL in report
    findings = json.loads((tmp_path / "findings.json").read_text())
    json.dumps(findings, allow_nan=False)            # strict JSON: no NaN or infinity
    assert findings["verdict"]["level"] in {"not_detected", "possible", "likely", "inconclusive"}
    assert "Overstriding" in capsys.readouterr().out


def test_demo_with_entered_speed(tmp_path):
    assert demo.main(["--out", str(tmp_path), "--speed", "3.0", "--height", "172"]) == 0
    assert json.loads((tmp_path / "findings.json").read_text())["speed"]["source"] == "entered"
