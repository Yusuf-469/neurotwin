"""Sensitivity analysis (RESEARCH.md §6.29): design guards and the analysis on known data."""

from neurotwin.experiments.seeds import _ALL, SENSITIVITY
from neurotwin.experiments.sensitivity import POLICIES, SCENARIO_KEYS, SETTINGS, analyse
from neurotwin.simulation.config import load_default_config


def test_default_setting_matches_config_and_others_change_one_assumption():
    config = load_default_config()
    base = SETTINGS["default"]
    assert all(getattr(config, k) == v for k, v in base.items())
    for name, setting in SETTINGS.items():
        changed = [k for k in base if setting[k] != base[k]]
        assert len(changed) == (0 if name == "default" else 1), name


def test_sensitivity_seeds_do_not_overlap_any_other_block():
    others = [r for name, r in _ALL.items() if name != "sensitivity"]
    assert all(set(SENSITIVITY).isdisjoint(r) for r in others)


def test_analysis_detects_direction_per_setting_and_names_the_best_rule():
    # Agent 10 lower than Load-Balancing everywhere, except 10 higher when m_os = 1.25.
    rows = []
    for setting in SETTINGS:
        gap = 10.0 if setting == "m_os=1.25" else -10.0
        for sc in SCENARIO_KEYS:
            for seed in range(20):
                for p in POLICIES:
                    j = 100.0 + seed
                    if p == "ppo_ensemble":
                        j += gap + 0.1 * (seed % 3)
                    elif p != "load_balancing":
                        j += 50.0
                    rows.append(
                        dict(setting=setting, scenario=sc, seed=seed, policy=p, J_per_day=j)
                    )
    results = analyse(rows)
    assert len(results) == len(SETTINGS) * len(SCENARIO_KEYS)
    for r in results:
        assert r["verdict"] == ("agent higher" if r["setting"] == "m_os=1.25" else "agent lower")
        assert r["best_rule"] == "load_balancing"
