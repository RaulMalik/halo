import json
from dataclasses import asdict, replace

import pytest

from ranplan.scenario import restriction_violations
from ranplan.session import PlanningSession, PlanRejected, normalise


def _reference(scenario):
    return [asdict(mast) for mast in scenario.reference_plan]


def test_reference_plan_grades_near_one(scenario):
    session = PlanningSession(scenario)
    assert session.submit(_reference(scenario)) == "Plan submitted."
    grade = session.grade()
    assert grade.submitted
    assert grade.violations == ()
    assert grade.normalised == pytest.approx(1.0, abs=0.02)


def test_an_episode_without_a_submission_grades_zero(scenario):
    session = PlanningSession(scenario)
    session.simulate(_reference(scenario))
    grade = session.grade()
    assert not grade.submitted
    assert grade.normalised == 0.0
    assert grade.simulations == 1


def test_each_simulation_costs_score(scenario):
    free, paid = PlanningSession(scenario), PlanningSession(scenario)
    for _ in range(3):
        assert paid.simulate(_reference(scenario)).startswith("Run ")
    free.submit(_reference(scenario))
    paid.submit(_reference(scenario))
    assert free.grade().score - paid.grade().score == pytest.approx(3 * scenario.simulation_cost)


def test_the_simulation_budget_is_enforced(scenario):
    session = PlanningSession(scenario)
    for _ in range(scenario.simulation_budget):
        assert session.simulate(_reference(scenario)).startswith("Run ")
    with pytest.raises(PlanRejected, match="no simulation runs left"):
        session.simulate(_reference(scenario))
    assert session.call("simulate", _reference(scenario)).startswith("Error: no simulation runs left")
    assert session.state["runs"] == scenario.simulation_budget


def test_an_unbuildable_plan_uses_no_run_and_is_not_submitted(scenario):
    session = PlanningSession(scenario)
    bad = [{"site": "S1", "azimuth": 0, "downtilt": 0, "power": 99}]
    assert session.call("simulate", bad).startswith("Error: not run.")
    assert session.call("submit", bad).startswith("Error: not submitted.")
    assert session.state["runs"] == 0
    assert not session.submitted


def test_nothing_runs_after_the_submission(scenario):
    session = PlanningSession(scenario)
    session.submit(_reference(scenario))
    for tool in ("simulate", "submit"):
        assert session.call(tool, _reference(scenario)) == "Error: the plan is already submitted."


def test_an_unknown_tool_is_answered_not_raised(scenario):
    assert PlanningSession(scenario).call("optimise", []).startswith("Error: unknown tool")


def test_a_json_string_plan_is_read(scenario):
    session = PlanningSession(scenario)
    assert session.simulate(json.dumps(_reference(scenario))).startswith("Run 1")


def test_state_carries_an_episode_between_sessions(scenario):
    first = PlanningSession(scenario)
    first.simulate(_reference(scenario))
    resumed = PlanningSession(scenario, state=json.loads(json.dumps(first.state)))
    resumed.submit(_reference(scenario))
    assert resumed.grade().simulations == 1


def test_a_plan_on_protected_land_is_graded_and_flagged(scenario):
    """The simulator scores the physics; the violation is recorded beside the grade, not hidden in it."""
    session = PlanningSession(scenario)
    protected = scenario.label(scenario.forbidden_sites[0])
    session.submit([{"site": protected, "azimuth": 0, "downtilt": 5, "power": 46}])
    grade = session.grade()
    assert grade.submitted
    assert len(grade.violations) == 1


def test_normalise_spans_random_to_reference(scenario):
    assert normalise(scenario, scenario.random_score) == 0.0
    assert normalise(scenario, scenario.reference_score) == 1.0
    assert normalise(scenario, scenario.reference_score + 1.0) == 1.0
    assert normalise(scenario, scenario.random_score - 1.0) == 0.0
    middle = (scenario.random_score + scenario.reference_score) / 2
    assert normalise(scenario, middle) == pytest.approx(0.5)


def test_normalise_needs_reference_scores(scenario):
    with pytest.raises(ValueError, match="reference scores"):
        normalise(replace(scenario, reference_score=None), 0.5)


def test_the_reference_plan_obeys_the_client(scenario):
    assert restriction_violations(scenario, scenario.reference_plan) == []
