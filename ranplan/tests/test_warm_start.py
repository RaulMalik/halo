import json

from ranplan.search import SearchSpace
from ranplan.session import SIMULATE_TOOL, SUBMIT_TOOL, PlanningSession
from ranplan.warm_start import at_budget, search_from, simulated_plans


def played(scenario, calls):
    """An episode record as the eval writes it, from tool calls played through a real session."""
    session = PlanningSession(scenario)
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": ""}]
    for number, (tool, masts) in enumerate(calls):
        call = {"id": f"call_{number}", "function": {"name": tool, "arguments": json.dumps({"masts": masts})}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": session.call(tool, masts)})
    return {"index": 0, "messages": messages}


def mast(scenario, site, power=30):
    return {"site": scenario.label(site), "azimuth": 90, "downtilt": 5, "power": power}


def test_a_run_on_a_forbidden_plan_is_kept_as_spent_and_a_refused_call_is_not(scenario):
    allowed = [site for site in scenario.sites if site not in scenario.forbidden_sites][:2]
    forbidden = scenario.forbidden_sites[0]
    episode = played(
        scenario,
        [
            (SIMULATE_TOOL, [mast(scenario, allowed[0])]),
            (SIMULATE_TOOL, [mast(scenario, forbidden)]),
            (SIMULATE_TOOL, [{"site": "no such site", "azimuth": 0, "downtilt": 5, "power": 30}]),
            (SIMULATE_TOOL, [mast(scenario, allowed[0]), mast(scenario, allowed[1])]),
            (SUBMIT_TOOL, [mast(scenario, allowed[1])]),
        ],
    )
    plans = simulated_plans(scenario, episode)
    # The forbidden plan used a run and is no start; the unbuildable one was refused and used none.
    assert [plan and [m.site for m in plan] for plan in plans] == [[allowed[0]], None, allowed]


def test_a_search_from_plans_pays_for_them_and_never_loses_their_best(campus, scenario):
    allowed = [site for site in scenario.sites if site not in scenario.forbidden_sites][:2]
    episode = played(
        scenario,
        [(SIMULATE_TOOL, [mast(scenario, allowed[0])]), (SIMULATE_TOOL, [mast(scenario, site) for site in allowed])],
    )
    plans = simulated_plans(scenario, episode)
    own = [SearchSpace(campus, scenario, 10).score(plan) for plan in plans]

    curve = search_from(campus, scenario, plans, budget=40)
    assert len(curve) == 40
    assert curve[0] == own[0] and curve[1] == max(own)
    assert all(later >= earlier for earlier, later in zip(curve, curve[1:], strict=False))
    assert at_budget(curve, 2) == max(own) and at_budget(curve, 600) == curve[-1]


def test_without_plans_the_search_starts_by_greedy(campus, scenario):
    assert search_from(campus, scenario, None, budget=25) == search_from(campus, scenario, [], budget=25)


def test_a_spent_run_is_charged_before_the_search_goes_on(campus, scenario):
    from_scratch = search_from(campus, scenario, None, budget=25)
    after_two_spent_runs = search_from(campus, scenario, [None, None], budget=25)
    assert len(after_two_spent_runs) == 25
    assert after_two_spent_runs[2:] == from_scratch[:23]
