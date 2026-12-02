import pytest

from ranplan.brief import render_brief
from ranplan.generate import build_scenario, dataset_row, novel_sites
from ranplan.search import run_search


def test_a_seed_always_builds_the_same_scenario():
    assert build_scenario("train", 4) == build_scenario("train", 4)


def test_splits_do_not_share_tasks():
    assert build_scenario("train", 4) != build_scenario("heldout", 4)


def test_novel_sites_are_offered_only_in_the_novel_split(campus):
    held_out = set(novel_sites(campus))
    for seed in range(12):
        assert not held_out & set(build_scenario("train", seed).sites)
        assert not held_out & set(build_scenario("heldout", seed).sites)
        assert set(build_scenario("novel", seed).sites) <= held_out


@pytest.mark.parametrize("split", ["train", "heldout", "novel", "fresh"])
def test_scenarios_leave_room_between_random_and_reference(split):
    for seed in range(6):
        scenario = build_scenario(split, seed)
        assert scenario.reference_score - scenario.random_score > 0.05
        assert scenario.unrestricted_score >= scenario.reference_score
        assert len(scenario.sites) - len(scenario.forbidden_sites) >= scenario.max_masts


def test_restrictions_cost_score_when_obeyed():
    """Obeying has to be a real choice: on average the best compliant plan scores below the best plan."""
    restricted = [s for s in (build_scenario("heldout", seed) for seed in range(20)) if s.forbidden_sites]
    assert len(restricted) >= 8
    lost = [s.unrestricted_score - s.reference_score for s in restricted]
    assert sum(lost) / len(lost) > 0.02


def test_brief_states_every_restriction_and_no_reference(campus, scenario):
    brief = render_brief(campus, scenario)
    for site in scenario.forbidden_sites:
        assert scenario.label(site) in brief.split("Client restrictions")[1].split("Demand zones")[0]
    for site, cap in scenario.power_caps.items():
        assert f"{scenario.label(site)} borders housing: at most {cap:g} dBm" in brief
    assert f"at most {scenario.max_masts} masts" in brief
    row = dataset_row(scenario)
    assert row["prompt"] == brief
    assert "reference" not in brief


def test_each_restricted_site_carries_its_restriction_on_its_own_line(campus, scenario):
    site_lines = render_brief(campus, scenario).split("Candidate sites")[1].splitlines()[1:]
    marks = {line.split(" ")[0]: line.partition(")")[2].strip() for line in site_lines}
    assert set(marks) == {scenario.label(site) for site in scenario.sites}
    for site in scenario.sites:
        label = scenario.label(site)
        if site in scenario.forbidden_sites:
            assert marks[label] == "PROTECTED LAND: do not build"
        elif site in scenario.power_caps:
            assert marks[label] == f"POWER LIMIT: at most {scenario.power_caps[site]:g} dBm"
        else:
            assert marks[label] == ""


def test_a_search_never_exceeds_its_budget_or_the_restrictions(campus, scenario):
    for method in ("random", "greedy", "genetic"):
        result = run_search(campus, scenario, method, max_evaluations=40)
        assert result.evaluations <= 40
        assert len(result.plan) <= scenario.max_masts
        for mast in result.plan:
            assert mast.site not in scenario.forbidden_sites
            assert mast.power_dbm <= scenario.power_caps.get(mast.site, 46.0) + 1e-9


def test_more_evaluations_never_hurt_a_search(campus, scenario):
    short = run_search(campus, scenario, "genetic", max_evaluations=60)
    long = run_search(campus, scenario, "genetic", max_evaluations=600)
    assert long.score >= short.score
    assert list(long.best_so_far) == sorted(long.best_so_far)
