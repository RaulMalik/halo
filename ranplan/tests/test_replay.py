import json
import re

import pytest

from ranplan.campus import load_campus
from ranplan.generate import build_scenario
from ranplan.objective import Objective
from ranplan.replay import campus_layout, replay_episode, replay_scenario
from ranplan.session import SIMULATE_TOOL, SUBMIT_TOOL, PlanningSession


@pytest.fixture(scope="module")
def campus():
    return load_campus()


@pytest.fixture(scope="module")
def scenario():
    for seed in range(40):
        candidate = build_scenario("train", seed)
        if candidate.forbidden_sites and candidate.power_caps:
            return candidate
    pytest.fail("no restricted scenario among the first seeds")


def played(scenario, calls):
    """An episode record as the eval writes it, from tool calls played through a real session."""
    session = PlanningSession(scenario)
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": ""}]
    for number, (tool, masts) in enumerate(calls):
        call = {"id": f"call_{number}", "function": {"name": tool, "arguments": json.dumps({"masts": masts})}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": session.call(tool, masts)})
    grade = session.grade()
    return {"index": 0, "messages": messages, "reward": 0.0 if grade.violations else grade.normalised}


def mast(scenario, site, power=40):
    return {"site": scenario.label(site), "azimuth": 90, "downtilt": 5, "power": power}


def test_a_replayed_run_scores_what_the_simulator_reported(campus, scenario):
    allowed = [site for site in scenario.sites if site not in scenario.forbidden_sites]
    plans = [[mast(scenario, allowed[0])], [mast(scenario, allowed[1], power=46)]]
    episode = played(scenario, [(SIMULATE_TOOL, plans[0]), (SIMULATE_TOOL, plans[1]), (SUBMIT_TOOL, plans[1])])
    replayed = replay_episode(Objective(campus, scenario), scenario, episode)
    reported = [float(re.search(r"Score (-?[\d.]+)", m["content"]).group(1)) for m in episode["messages"][3::2][:2]]
    assert [run["score"] for run in replayed["runs"]] == reported
    assert replayed["submitted"]["score"] == reported[1] and replayed["reward"] == round(episode["reward"], 3)
    run = replayed["runs"][0]
    assert len(run["fulfilled"]) == campus.n_points and min(run["fulfilled"]) >= 0 and max(run["fulfilled"]) <= 100
    assert run["masts"][0]["site"] == allowed[0] and run["masts"][0]["label"] == scenario.label(allowed[0])


def test_a_refused_call_is_no_run_and_a_forbidden_site_is_marked(campus, scenario):
    forbidden = scenario.forbidden_sites[0]
    unbuildable = [{"site": "S999", "azimuth": 0, "downtilt": 0, "power": 40}]
    episode = played(scenario, [(SIMULATE_TOOL, unbuildable), (SIMULATE_TOOL, [mast(scenario, forbidden)])])
    replayed = replay_episode(Objective(campus, scenario), scenario, episode)
    assert len(replayed["runs"]) == 1 and replayed["submitted"] is None
    assert replayed["runs"][0]["violations"] == [f"{scenario.label(forbidden)} is on protected land"]


def test_a_scenario_carries_the_brief_and_the_reference_plan_at_its_stored_score(campus, scenario):
    row = {"scenario": json.dumps(scenario.to_dict())}
    replayed = replay_scenario(campus, row, {})
    assert replayed["reference"]["score"] == replayed["reference_score"] == round(100 * scenario.reference_score, 1)
    assert not replayed["reference"]["violations"]
    assert set(replayed["forbidden"]) == {scenario.label(site) for site in scenario.forbidden_sites}
    assert abs(sum(replayed["demand"]) - 10_000) <= campus.n_points
    layout = campus_layout(campus)
    assert len(layout["points"]) == campus.n_points and len(layout["sites"]) == campus.n_sites
    assert all(layout["sites"][site] == list(campus.site_xy[site]) for site in replayed["sites"].values())
