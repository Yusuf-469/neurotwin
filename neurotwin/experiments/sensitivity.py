"""Sensitivity of the v3 result to the two most influential assumptions (RESEARCH.md §6.29).

One assumption is changed at a time: the off-service length-of-stay multiplier and the
deterioration hazard. The agent is not retrained and the baselines are not re-tuned, so this
asks whether the conclusion survives if the assumed hospital was wrong.

Run: python -m neurotwin.experiments.sensitivity --workers 10
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .evaluate import BASELINES, ROOT, run_job, write_rows
from .seeds import SENSITIVITY, require_split
from .statistics import apply_holm, compare
from .v3 import V3_DIR

OUT = ROOT / "docs" / "data" / "sensitivity"
SCENARIO_KEYS = "ABCDE"
POLICIES = ("ppo_ensemble",) + BASELINES
# "default" repeats the configured values, as the reference on the same seeds.
SETTINGS: dict[str, dict[str, float]] = {
    "default": {"off_service_los_multiplier": 1.1, "deterioration_hazard_per_day": 0.01},
    "m_os=1.0": {"off_service_los_multiplier": 1.0, "deterioration_hazard_per_day": 0.01},
    "m_os=1.25": {"off_service_los_multiplier": 1.25, "deterioration_hazard_per_day": 0.01},
    "h_det=0.005": {"off_service_los_multiplier": 1.1, "deterioration_hazard_per_day": 0.005},
    "h_det=0.02": {"off_service_los_multiplier": 1.1, "deterioration_hazard_per_day": 0.02},
}


def verdict(comparison) -> str:
    """Pre-registered reading of one comparison (§6.29)."""
    if not comparison.significant_holm:
        return "no significant difference"
    return "agent lower" if comparison.diff_mean < 0 else "agent higher"


def analyse(rows: list[dict]) -> list[dict]:
    """J of the agent vs Load-Balancing per setting and scenario; Holm over the whole family.

    The lowest-cost rule of each cell is added descriptively.
    """
    values: dict[tuple, dict[int, float]] = {}
    for r in rows:
        key = (r["setting"], r["scenario"], r["policy"])
        values.setdefault(key, {})[int(r["seed"])] = float(r["J_per_day"])

    def vec(setting: str, scenario: str, policy: str) -> np.ndarray:
        by_seed = values[setting, scenario, policy]
        return np.array([by_seed[s] for s in sorted(by_seed)])

    cells = [(s, sc) for s in SETTINGS for sc in SCENARIO_KEYS]
    comparisons = [
        compare(
            sc,
            "J_per_day",
            "load_balancing",
            vec(s, sc, "ppo_ensemble")[None, :],
            vec(s, sc, "load_balancing"),
        )
        for s, sc in cells
    ]
    apply_holm(comparisons)
    out = []
    for (s, sc), c in zip(cells, comparisons):
        means = {p: float(vec(s, sc, p).mean()) for p in POLICIES}
        out.append(
            {
                "setting": s,
                **c.as_dict(),
                "rel_diff_pct": 100 * c.diff_mean / c.baseline_mean,
                "verdict": verdict(c),
                "mean_J": means,
                "best_rule": min(BASELINES, key=means.get),
            }
        )
    return out


def main() -> None:
    """Command-line entry point: run the whole matrix once and analyse it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if (OUT / "results.json").exists():
        raise SystemExit("the sensitivity seed block has already been used; refusing to run again")
    seeds = list(SENSITIVITY)
    require_split(seeds, "sensitivity")
    work = [
        (name, (p, 0 if p == "ppo_ensemble" else -1, sc, s, str(V3_DIR), overrides))
        for name, overrides in SETTINGS.items()
        for p in POLICIES
        for sc in SCENARIO_KEYS
        for s in seeds
    ]
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for (name, _), row in zip(work, ex.map(run_job, [j for _, j in work], chunksize=4)):
            rows.append({"setting": name, **row})
            if len(rows) % 500 == 0:
                print(f"{len(rows)}/{len(work)} {time.perf_counter() - t0:.0f} s", flush=True)
    write_rows(rows, OUT / "episodes.csv")
    results = analyse(rows)
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    for r in results:
        print(
            f"{r['setting']:12s} {r['scenario']} {r['rel_diff_pct']:+6.1f}% "
            f"[{r['ci_low']:8.1f}, {r['ci_high']:8.1f}] p_holm {r['p_holm']:.4f} "
            f"{r['verdict']}; best rule {r['best_rule']}"
        )


if __name__ == "__main__":
    main()
