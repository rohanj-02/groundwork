"""How the limits in rules/steps.yaml fall on the healthy and injured Running Injury Clinic runners.

    python scripts/compare_steps_rule.py      # needs data/ric2024/trials; prints only

The injured runners were measured while injured, so this shows an association at best.
"""
from __future__ import annotations

from multiprocessing import Pool

import build_reference_extras as extras
import build_reference_ric as base
import numpy as np

from gaitcoach.checks import narrow_steps_check, step_rate_check


def odds_ratio(outcome: np.ndarray, factor: np.ndarray, others: list[np.ndarray]) -> tuple[float, float, float]:
    """Logistic regression by Newton's method: the factor's odds ratio with its 95% interval, holding the others fixed."""
    X = np.c_[(np.ones(len(outcome)), *others, factor)]
    b = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ b))
        info = (X * (p * (1 - p))[:, None]).T @ X
        b += np.linalg.solve(info, X.T @ (outcome - p))
    se = float(np.sqrt(np.linalg.inv(info)[-1, -1]))
    return tuple(float(np.exp(b[-1] + k * se)) for k in (0, -1.96, 1.96))


def main() -> None:
    sel = {(r["sub_id"], r["filename"]): r for r in base.read_selection()}
    rows = []
    with Pool(4) as pool:
        for group in ("healthy", "injured"):
            keep, _ = base.load_rows(group)
            jobs = [(base.npz_path(sel[k]), sel[k]) for k in ((r["sub_id"], r["filename"]) for r in keep)]
            for r, m, (_, meta) in zip(keep, pool.map(extras.measure, jobs, chunksize=8), jobs):
                rows.append({"injured": group == "injured", "low": step_rate_check(r["cadence_spm"])["result"] == "low",
                             "narrow": narrow_steps_check(m["step_width"])["result"], "speed": r["speed_belt_ms"],
                             "height": float(meta["height_cm"] or "nan"), "sex": r["sex"]})
    for group in (False, True):
        g = [r for r in rows if r["injured"] == group]
        share = lambda test: f"{np.mean([test(r) for r in g]):.0%}"      # noqa: E731
        print(f"{'injured' if group else 'healthy'} (n = {len(g)}): step rate low {share(lambda r: r['low'])}; narrow steps "
              f"yes {share(lambda r: r['narrow'] == 'yes')}, borderline {share(lambda r: r['narrow'] == 'borderline')}, "
              f"no {share(lambda r: r['narrow'] == 'no')}")
    full = [r for r in rows if np.isfinite(r["height"]) and r["sex"] in ("male", "female")]
    col = lambda f: np.array([f(r) for r in full], float)      # noqa: E731
    others = [col(lambda r: (r["height"] - 172) / 10), col(lambda r: r["speed"] - 2.6), col(lambda r: r["sex"] == "female")]
    for name, test in (("low step rate", lambda r: r["low"]), ("narrow steps", lambda r: r["narrow"] == "yes")):
        print(f"{name}, injured against healthy at the same height, speed and sex (n = {len(full)}): "
              "odds ratio {:.2f} ({:.2f} to {:.2f})".format(*odds_ratio(col(lambda r: r["injured"]), col(test), others)))


if __name__ == "__main__":
    main()
