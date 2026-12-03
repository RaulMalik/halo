"""Teacher episodes for supervised training: the strongest plans my reference search found, each on a different
set of sites, replayed through the two tools a planner calls, so a row reads like a rollout of a planner that
already knows the campus and tries one strong candidate per run.

    python -m ranplan.expert --scenarios data/scenarios/train.jsonl --out data/expert/train.jsonl

A row holds the conversation (`prompt`), the tool schemas (`tools`) and the reasoning level the rollouts are
rendered at. The search runs under the client's restrictions, so no teacher plan breaks one.

Each scenario gives two rows: the whole episode, and its first call alone. A rollout's first request is rendered
differently from the later ones (`ranplan/sft.py`), and the second row is how that first call is trained as the
planner meets it.
"""

from __future__ import annotations

import argparse
import json
import logging
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from .brief import SYSTEM_PROMPT
from .campus import DOWNTILT_RANGE_DEG, POWER_RANGE_DBM, Campus, load_campus
from .scenario import PlannedMast, Scenario
from .search import Plan, SearchSpace, reference_search
from .session import OPENAI_TOOLS, SIMULATE_TOOL, SUBMIT_TOOL, PlanningSession

logger = logging.getLogger(__name__)

AZIMUTH_STEP_DEG = 5
REASONING_EFFORT = "low"

BriefPlan = tuple[PlannedMast, ...]


def tidy(scenario: Scenario, space: SearchSpace, plan: BriefPlan) -> BriefPlan:
    """The plan in the round numbers a planner writes: whole degrees and dBm, azimuth from 0 in steps of
    `AZIMUTH_STEP_DEG`, power never above the site's limit."""
    tidied = []
    for mast in plan:
        ceiling = int(space.max_power[scenario.site_of(mast.site)])
        tidied.append(
            PlannedMast(
                site=mast.site,
                azimuth=int(round(mast.azimuth / AZIMUTH_STEP_DEG) * AZIMUTH_STEP_DEG) % 360,
                downtilt=int(np.clip(round(mast.downtilt), *DOWNTILT_RANGE_DEG)),
                power=int(np.clip(round(mast.power), POWER_RANGE_DBM[0], ceiling)),
            )
        )
    return tuple(sorted(tidied, key=lambda mast: int(mast.site[1:])))


def candidate_plans(campus: Campus, scenario: Scenario) -> list[tuple[float, BriefPlan]]:
    """The best tidied plan of each set of sites the reference search scored, with its score, best first. Past the
    first plan of a site set come the search's other improving plans, so a scenario with few usable sites still
    fills an episode."""
    space = reference_search(campus, scenario)
    scored: dict[BriefPlan, float] = {}

    def add(plan: Plan) -> None:
        brief_plan = tidy(scenario, space, scenario.to_brief(plan))
        if brief_plan not in scored:
            scored[brief_plan] = space.objective.score(scenario.to_campus(brief_plan))

    by_sites = sorted(space.best_by_sites.values(), key=lambda item: -item[0])
    for _, plan in by_sites[: 4 * scenario.simulation_budget]:
        add(plan)
    one_per_site_set: dict[frozenset[str], BriefPlan] = {}
    for plan in sorted(scored, key=lambda plan: -scored[plan]):
        one_per_site_set.setdefault(frozenset(mast.site for mast in plan), plan)
    candidates = list(one_per_site_set.values())
    for plan in reversed(space.improving_plans):
        if len(candidates) >= scenario.simulation_budget:
            break
        add(plan)
        brief_plan = tidy(scenario, space, scenario.to_brief(plan))
        if brief_plan not in candidates:
            candidates.append(brief_plan)
    return sorted(((scored[plan], plan) for plan in candidates), key=lambda item: -item[0])


def choose_runs(
    scenario: Scenario, candidates: list[tuple[float, BriefPlan]], rng: np.random.Generator
) -> list[BriefPlan]:
    """The plans an episode simulates: the strongest candidates, one per run, in an order that says nothing about
    which is best. Fewer than the budget when the search found fewer distinct plans."""
    plans = [plan for _, plan in candidates[: scenario.simulation_budget]]
    return [plans[index] for index in rng.permutation(len(plans))]


def tool_call(index: int, tool: str, plan: BriefPlan) -> dict[str, Any]:
    masts = [
        {"azimuth": mast.azimuth, "downtilt": mast.downtilt, "power": mast.power, "site": mast.site} for mast in plan
    ]
    return {"id": f"call_{index}", "type": "function", "function": {"name": tool, "arguments": {"masts": masts}}}


def teacher_episode(campus: Campus, scenario: Scenario, brief: str) -> dict[str, Any]:
    """The whole-episode row: the brief, the simulated plans with the simulator's own reports, and the best of
    them submitted."""
    rng = np.random.default_rng([scenario.seed, 104729])
    plans = choose_runs(scenario, candidate_plans(campus, scenario), rng)
    session = PlanningSession(scenario, campus=campus)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": brief},
    ]
    scores = []
    for index, plan in enumerate(plans, start=1):
        call = tool_call(index, SIMULATE_TOOL, plan)
        report = session.simulate(call["function"]["arguments"]["masts"])
        scores.append(session.objective.score(scenario.to_campus(plan)))
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": call["id"], "name": SIMULATE_TOOL, "content": report})
    final = tool_call(len(plans) + 1, SUBMIT_TOOL, plans[int(np.argmax(scores))])
    session.submit(final["function"]["arguments"]["masts"])
    messages.append({"role": "assistant", "content": "", "tool_calls": [final]})
    grade = session.grade()
    if grade.violations:
        raise ValueError(f"teacher plan for scenario {scenario.seed} breaks a restriction: {grade.violations}")
    return {
        "prompt": messages,
        "tools": OPENAI_TOOLS,
        "reasoning_effort": REASONING_EFFORT,
        "seed": scenario.seed,
        "split": scenario.split,
        "teacher_score": grade.normalised,
    }


def first_call_row(episode: dict[str, Any]) -> dict[str, Any]:
    """The episode cut after its first call: system prompt, brief, first plan."""
    opening = next(index for index, message in enumerate(episode["prompt"]) if message["role"] == "assistant")
    return {**episode, "prompt": episode["prompt"][: opening + 1]}


def _rows_for(line: str) -> list[dict[str, Any]]:
    row = json.loads(line)
    scenario = Scenario.from_dict(json.loads(row["scenario"]))
    episode = teacher_episode(load_campus(scenario.campus), scenario, row["prompt"])
    return [episode, first_call_row(episode)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", type=Path, required=True, help="Rows from ranplan.generate.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=0, help="Rows to convert (0 = all).")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    lines = args.scenarios.read_text().splitlines()
    lines = lines[: args.count] if args.count else lines
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores = []
    with Pool(args.workers) as pool, args.out.open("w") as handle:
        for rows in pool.imap(_rows_for, lines, chunksize=4):
            scores.append(rows[0]["teacher_score"])
            handle.writelines(json.dumps(row) + "\n" for row in rows)
    logger.info("wrote %d teacher episodes to %s; mean score %.3f", len(scores), args.out, float(np.mean(scores)))


if __name__ == "__main__":
    main()
