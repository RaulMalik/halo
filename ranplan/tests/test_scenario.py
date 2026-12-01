import json
from dataclasses import asdict, replace

import pytest

from ranplan.objective import Objective
from ranplan.scenario import Frame, PlannedMast, Scenario, parse_plan, restriction_violations

FRAMES = [Frame(turns, mirrored, (130.0, -40.0)) for turns in range(4) for mirrored in (False, True)]


@pytest.mark.parametrize("frame", FRAMES)
def test_azimuth_round_trips_through_a_frame(frame):
    for azimuth in (-170.0, -45.0, 0.0, 30.0, 90.0, 179.0):
        back = frame.azimuth_to_brief(frame.azimuth_to_campus(azimuth))
        assert (back - azimuth + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("frame", FRAMES)
def test_a_plan_scores_the_same_in_every_frame(campus, scenario, frame):
    """The frame changes how a plan is written, never what it is worth."""
    turned = replace(scenario, frame=frame)
    campus_plan = scenario.to_campus(scenario.reference_plan)
    rewritten = turned.to_brief(campus_plan)
    assert Objective(campus, turned).score(turned.to_campus(rewritten)) == pytest.approx(
        Objective(campus, scenario).score(campus_plan), abs=2e-3
    )


def test_a_frame_moves_the_coordinates_a_brief_shows(campus, scenario):
    here = scenario.frame.to_brief(campus.site_xy[:5])
    there = replace(scenario.frame, quarter_turns=(scenario.frame.quarter_turns + 1) % 4).to_brief(campus.site_xy[:5])
    assert not (here == there).all()


def test_scenario_survives_json(scenario):
    assert Scenario.from_dict(json.loads(json.dumps(scenario.to_dict()))) == scenario


def test_parse_plan_accepts_the_reference_plan(scenario):
    plan, errors = parse_plan(scenario, [asdict(mast) for mast in scenario.reference_plan])
    assert errors == []
    assert tuple(plan) == scenario.reference_plan


@pytest.mark.parametrize(
    ("masts", "fragment"),
    [
        ("S1", "must be a list"),
        ([], "no masts"),
        ([{"site": "S1", "azimuth": 0, "downtilt": 0}], "missing power"),
        ([{"site": "S999", "azimuth": 0, "downtilt": 0, "power": 40}], "not a candidate site"),
        ([{"site": "S1", "azimuth": 0, "downtilt": 0, "power": 60}], "outside 30 to 46"),
        ([{"site": "S1", "azimuth": 0, "downtilt": 40, "power": 40}], "outside -5 to 25"),
        ([{"site": "S1", "azimuth": "north", "downtilt": 0, "power": 40}], "must be numbers"),
        ([{"site": "S1", "azimuth": 0, "downtilt": 0, "power": 40}] * 2, "listed twice"),
    ],
)
def test_parse_plan_names_what_is_unbuildable(scenario, masts, fragment):
    _, errors = parse_plan(scenario, masts)
    assert any(fragment in error for error in errors), errors


def test_parse_plan_enforces_the_mast_limit(scenario):
    masts = [{"site": f"S{i + 1}", "azimuth": 0, "downtilt": 5, "power": 40} for i in range(scenario.max_masts + 1)]
    _, errors = parse_plan(scenario, masts)
    assert any("the limit is" in error for error in errors)


def test_restrictions_are_reported_but_not_parse_errors(scenario):
    protected = scenario.label(scenario.forbidden_sites[0])
    capped_site, cap = next(iter(scenario.power_caps.items()))
    plan, errors = parse_plan(
        scenario,
        [
            {"site": protected, "azimuth": 0, "downtilt": 5, "power": 40},
            {"site": scenario.label(capped_site), "azimuth": 0, "downtilt": 5, "power": cap + 3},
        ],
    )
    assert errors == []
    violations = restriction_violations(scenario, plan)
    assert len(violations) == 2
    assert "protected land" in violations[0]
    assert "exceeds" in violations[1]


def test_a_capped_site_at_its_cap_is_compliant(scenario):
    capped_site, cap = next(iter(scenario.power_caps.items()))
    plan = [PlannedMast(scenario.label(capped_site), 0.0, 5.0, cap)]
    assert restriction_violations(scenario, plan) == []
