import json

import numpy as np
import pytest

from ranplan.brief import render_brief
from ranplan.campus import load_campus
from ranplan.expert import best_first_call, candidate_plans, choose_runs, first_call_row, teacher_episode, tidy
from ranplan.generate import build_scenario
from ranplan.scenario import restriction_violations
from ranplan.search import reference_search
from ranplan.session import SIMULATE_TOOL, SUBMIT_TOOL, normalise


@pytest.fixture(scope="module")
def campus():
    return load_campus()


@pytest.fixture(scope="module")
def scenario(campus):
    # A seed whose scenario carries protected sites and a power limit.
    for seed in range(40):
        candidate = build_scenario("train", seed)
        if candidate.forbidden_sites and candidate.power_caps:
            return candidate
    pytest.fail("no restricted scenario among the first seeds")


def test_the_candidates_start_at_the_reference_differ_in_sites_and_obey_the_client(campus, scenario):
    candidates = candidate_plans(campus, scenario)
    scores = [score for score, _ in candidates]
    assert scores == sorted(scores, reverse=True) and normalise(scenario, scores[0]) > 0.9
    top = [plan for _, plan in candidates[: scenario.simulation_budget]]
    assert len(top) == scenario.simulation_budget
    assert len({frozenset(mast.site for mast in plan) for plan in top}) == len(top)
    assert not any(restriction_violations(scenario, plan) for _, plan in candidates)


def test_tidy_writes_whole_numbers_and_keeps_a_power_limit(campus, scenario):
    space = reference_search(campus, scenario)
    capped = next(iter(scenario.power_caps))
    plan = tidy(scenario, space, scenario.to_brief((space.aimed_mast(capped, power_dbm=46.0),)))
    (mast,) = plan
    assert mast.power <= scenario.power_caps[capped]
    assert all(isinstance(value, int) for value in (mast.azimuth, mast.downtilt, mast.power))
    assert 0 <= mast.azimuth < 360 and mast.azimuth % 5 == 0


def test_an_episode_spends_the_budget_and_submits_its_best_run(campus, scenario):
    row = teacher_episode(campus, scenario, render_brief(campus, scenario))
    calls = [m["tool_calls"][0]["function"] for m in row["prompt"] if m["role"] == "assistant"]
    reports = [m["content"] for m in row["prompt"] if m["role"] == "tool"]
    assert [c["name"] for c in calls] == [SIMULATE_TOOL] * scenario.simulation_budget + [SUBMIT_TOOL]
    assert len(reports) == scenario.simulation_budget and row["prompt"][-1]["role"] == "assistant"
    scores = [float(text.split("Score ")[1].split(" ")[0]) for text in reports]
    # A report shows one decimal, so two runs can read alike; the submitted one reads as the best.
    submitted = [c["arguments"] for c in calls[:-1]].index(calls[-1]["arguments"])
    assert scores[submitted] == max(scores)
    assert row["teacher_score"] > 0.9
    json.dumps(row)


def test_the_first_call_row_opens_with_the_plan_the_episode_submits(campus, scenario):
    episode = teacher_episode(campus, scenario, render_brief(campus, scenario))
    row = first_call_row(episode)
    assert [m["role"] for m in row["prompt"]] == ["system", "user", "assistant"]
    assert row["prompt"][:2] == episode["prompt"][:2] and row["tools"] == episode["tools"]
    first, submitted = row["prompt"][-1]["tool_calls"][0], episode["prompt"][-1]["tool_calls"][0]
    assert first["function"]["name"] == SIMULATE_TOOL and first["id"] == "call_1"
    assert first["function"]["arguments"] == submitted["function"]["arguments"]


def test_a_first_call_made_without_the_episode_is_the_same_row(campus, scenario):
    brief = render_brief(campus, scenario)
    alone = best_first_call(campus, scenario, brief)
    assert alone["prompt"] == first_call_row(teacher_episode(campus, scenario, brief))["prompt"]
    assert alone["teacher_score"] > 0.9 and alone["seed"] == scenario.seed


def test_the_runs_are_the_strongest_candidates_in_an_order_that_varies(campus, scenario):
    candidates = candidate_plans(campus, scenario)
    strongest = {plan for _, plan in candidates[: scenario.simulation_budget]}
    best = candidates[0][1]
    positions = set()
    for seed in range(30):
        plans = choose_runs(scenario, candidates, np.random.default_rng(seed))
        assert set(plans) == strongest
        positions.add(plans.index(best))
    assert len(positions) >= 4
