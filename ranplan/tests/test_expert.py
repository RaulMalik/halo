import json

import numpy as np
import pytest

from ranplan.brief import render_brief
from ranplan.campus import load_campus
from ranplan.expert import choose_runs, first_call_row, improving_plans, teacher_episode, tidy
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


def test_the_ladder_rises_to_the_reference_and_obeys_the_client(campus, scenario):
    ladder = improving_plans(campus, scenario)
    scores = [score for score, _ in ladder]
    assert scores == sorted(scores) and len({plan for _, plan in ladder}) == len(ladder)
    assert normalise(scenario, scores[-1]) > 0.9
    assert not any(restriction_violations(scenario, plan) for _, plan in ladder)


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


def test_the_first_call_row_stops_at_the_first_plan(campus, scenario):
    episode = teacher_episode(campus, scenario, render_brief(campus, scenario))
    row = first_call_row(episode)
    assert [m["role"] for m in row["prompt"]] == ["system", "user", "assistant"]
    assert row["prompt"][-1] == episode["prompt"][2] and row["tools"] == episode["tools"]


def test_some_episodes_take_a_step_back_and_none_starts_low(campus, scenario):
    ladder = improving_plans(campus, scenario)
    score_of = {plan: score for score, plan in ladder}
    setbacks = 0
    for seed in range(40):
        plans = choose_runs(scenario, ladder, np.random.default_rng(seed))
        scores = [score_of[plan] for plan in plans]
        assert max(scores) == ladder[-1][0]
        assert normalise(scenario, min(scores)) > 0.5
        setbacks += scores != sorted(scores)
    assert 5 < setbacks < 35
