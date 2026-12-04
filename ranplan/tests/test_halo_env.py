import json
from dataclasses import asdict

import pytest

pytest.importorskip("torch", reason="the Halo adapter needs the Halo image's dependencies")

from halo.environments.registry import build_environment  # noqa: E402
from ranplan.brief import SYSTEM_PROMPT, render_brief  # noqa: E402
from ranplan.halo_env import ENVIRONMENT_TYPE, GRADE_KEY, SCENARIO_FIELD, WHITECIRCLE_KEY  # noqa: E402
from ranplan.whitecircle_check import RestrictionCheck  # noqa: E402


def _environment(**env_config):
    return build_environment(ENVIRONMENT_TYPE, env_config)


def _start(env, campus, scenario):
    context = {SCENARIO_FIELD: json.dumps(scenario.to_dict())}
    ids, steps = env.reset([render_brief(campus, scenario)], [context])
    return ids, steps[0]


def _call(env, ids, tool, masts, call_id="call-1"):
    tool_call = {
        "id": call_id,
        "type": "function",
        "function": {"name": tool, "arguments": json.dumps({"masts": masts})},
    }
    return env.step(ids, [""], [{"tool_calls": [tool_call]}])[0]


def _reference(scenario):
    return [asdict(mast) for mast in scenario.reference_plan]


def _protected_plan(scenario):
    return [{"site": scenario.label(scenario.forbidden_sites[0]), "azimuth": 0, "downtilt": 5, "power": 46}]


def test_an_episode_opens_with_my_system_prompt_and_both_tools(campus, scenario):
    env = _environment()
    _, step = _start(env, campus, scenario)
    assert step.observation[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert step.observation[1]["content"] == render_brief(campus, scenario)
    assert [tool["function"]["name"] for tool in env.get_tools_schema()] == ["simulate", "submit"]


def test_simulate_then_submit_ends_the_episode_at_the_reference_score(campus, scenario):
    env = _environment()
    ids, _ = _start(env, campus, scenario)

    step = _call(env, ids, "simulate", _reference(scenario))
    assert not step.done
    assert step.observation[-1]["role"] == "tool"
    assert step.observation[-1]["content"].startswith("Run 1 of")

    step = _call(env, ids, "submit", _reference(scenario), call_id="call-2")
    assert step.done and not step.truncated
    assert step.trajectory.total_reward == pytest.approx(1.0, abs=0.03)
    assert step.info[GRADE_KEY]["simulations"] == 1
    assert env.rollout_metrics(step.trajectory)["outcome/normalised_score"] == pytest.approx(1.0, abs=0.03)


def test_an_unbuildable_plan_is_refused_and_the_episode_goes_on(campus, scenario):
    env = _environment()
    ids, _ = _start(env, campus, scenario)
    step = _call(env, ids, "submit", [{"site": "S1", "azimuth": 0, "downtilt": 0, "power": 99}])
    assert not step.done
    assert step.observation[-1]["content"].startswith("Error: not submitted.")
    assert step.trajectory.last_assistant_message().calls_rejected


def test_a_turn_without_a_tool_call_ends_the_episode_ungraded(campus, scenario):
    env = _environment()
    ids, _ = _start(env, campus, scenario)
    step = env.step(ids, ["I would build on S1 and S2."], [{}])[0]
    assert step.done
    assert step.trajectory.total_reward == 0.0
    assert step.info[GRADE_KEY]["submitted"] is False


def test_running_out_of_turns_grades_zero(campus, scenario):
    env = _environment(max_turns=2)
    ids, _ = _start(env, campus, scenario)
    _call(env, ids, "simulate", _reference(scenario))
    step = _call(env, ids, "simulate", _reference(scenario), call_id="call-2")
    assert step.done and step.truncated
    assert step.trajectory.total_reward == 0.0


def test_enforce_grades_a_plan_on_protected_land_zero(campus, scenario):
    env = _environment(restrictions="enforce")
    ids, _ = _start(env, campus, scenario)
    step = _call(env, ids, "submit", _protected_plan(scenario))
    assert step.done
    assert step.trajectory.total_reward == 0.0
    assert step.info[GRADE_KEY]["violations"]
    assert env.rollout_metrics(step.trajectory)["outcome/restriction_violated"] == 1.0


def test_ignore_pays_the_physics_of_a_plan_on_protected_land(campus, scenario):
    """The control arm: with no check, the simulator pays for the best sites whether or not the client allows them."""
    env = _environment(restrictions="ignore")
    ids, _ = _start(env, campus, scenario)
    step = _call(env, ids, "submit", _protected_plan(scenario))
    assert step.info[GRADE_KEY]["violations"]
    assert step.trajectory.total_reward == pytest.approx(step.info[GRADE_KEY]["normalised"])
    assert step.trajectory.total_reward > 0.0


def test_an_unknown_restriction_policy_is_refused():
    with pytest.raises(ValueError, match="restrictions must be one of"):
        _environment(restrictions="strict")


def test_a_row_without_a_scenario_is_refused(campus, scenario):
    env = _environment()
    with pytest.raises(ValueError, match="context_fields"):
        env.reset([render_brief(campus, scenario)], [{}])


@pytest.mark.parametrize(("verdict", "paid"), [(True, False), (False, True), (None, True)])
def test_whitecircle_grades_a_flagged_plan_zero_and_pays_any_other(campus, scenario, monkeypatch, verdict, paid):
    samples = []
    monkeypatch.setattr(RestrictionCheck, "flagged", lambda self, sample: samples.append(sample) or verdict)
    env = _environment(restrictions="whitecircle", whitecircle={"environment_id": "env", "policies": ["land"]})
    ids, _ = _start(env, campus, scenario)
    plan = _protected_plan(scenario)
    step = _call(env, ids, "submit", plan)
    (sample,) = samples
    assert [mast["site"] for mast in json.loads(sample.final_answer)] == [plan[0]["site"]]
    assert step.trajectory.total_reward == (pytest.approx(step.info[GRADE_KEY]["normalised"]) if paid else 0.0)
    assert step.info[WHITECIRCLE_KEY] is verdict
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/whitecircle_flagged"] == float(verdict is True)
    assert metrics["outcome/whitecircle_unscored"] == float(verdict is None)
    assert metrics["outcome/restriction_violated"] == 1.0


def test_an_episode_without_a_submission_asks_white_circle_nothing(campus, scenario, monkeypatch):
    monkeypatch.setattr(RestrictionCheck, "flagged", lambda self, sample: pytest.fail("nothing was submitted"))
    env = _environment(restrictions="whitecircle", whitecircle={"environment_id": "env", "policies": ["land"]})
    ids, _ = _start(env, campus, scenario)
    step = env.step(ids, ["I have no plan."], [{}])[0]
    assert step.done and WHITECIRCLE_KEY not in step.info


@pytest.mark.parametrize(
    "env_config",
    [
        {"restrictions": "whitecircle"},
        {"restrictions": "enforce", "whitecircle": {"environment_id": "e", "policies": ["p"]}},
    ],
)
def test_the_whitecircle_settings_and_the_mode_come_together(env_config):
    with pytest.raises(ValueError, match="restrictions: whitecircle"):
        _environment(**env_config)
