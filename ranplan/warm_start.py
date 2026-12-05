"""A classical search that starts from a model's plans, against the same search started by greedy.

    python -m ranplan.warm_start --scenarios data/scenarios/heldout.jsonl \\
        --episodes trained=<eval folder>/heldout.jsonl base=<eval folder>/heldout.jsonl \\
        --out competition/artifacts/warm-start-heldout.json

Every start is followed by the same search: coordinate descent, then a genetic search seeded with what was
found. A planner gives two starts: its plans alone, and its plans with a greedy search after their descent
(`<name>+greedy`). A budget counts every simulator evaluation, the model's own runs included. Scores are on the
eval's scale, without the eval's charge per run, as in `ranplan.baselines`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from .campus import Campus, load_campus
from .replay import first_episodes, tool_calls
from .report import mean, standard_error
from .scenario import Scenario, parse_plan, restriction_violations
from .search import BudgetSpent, Plan, SearchSpace, genetic, greedy, refine
from .session import SIMULATE_TOOL, normalise

logger = logging.getLogger(__name__)

BUDGETS = (6, 12, 30, 60, 120, 600)
GREEDY_START = "greedy"
THEN_GREEDY = "+greedy"


def simulated_plans(scenario: Scenario, episode: dict[str, Any]) -> list[Plan]:
    """The plans an episode ran through the simulator that keep the client's restrictions, in order."""
    plans = []
    for name, masts, reply in tool_calls(episode["messages"]):
        if name != SIMULATE_TOOL or reply.startswith("Error"):
            continue
        plan, errors = parse_plan(scenario, json.loads(masts) if isinstance(masts, str) else masts)
        if not errors and not restriction_violations(scenario, plan):
            plans.append(tuple(scenario.to_campus(plan)))
    return plans


def search_from(
    campus: Campus, scenario: Scenario, plans: list[Plan] | None, budget: int, then_greedy: bool = False
) -> tuple[float, ...]:
    """The best score after each evaluation of a search that starts from `plans`, or from greedy when there are
    none. Scoring the given plans is charged like any other evaluation. With `then_greedy` a greedy search
    follows the descent from the plans, and the genetic search is seeded with both."""
    space = SearchSpace(campus, scenario, budget)
    rng = np.random.default_rng([scenario.seed, 104729])
    seeds: list[Plan] = list(plans or ())
    with contextlib.suppress(BudgetSpent):
        if plans:
            scores = [space.score(plan) for plan in plans]
            best = int(np.argmax(scores))
            refine(space, plans[best], current=scores[best])
            seeds.append(space.best_plan)
        if then_greedy or not plans:
            greedy(space, rng)
        genetic(space, rng, seeds=(space.best_plan, *seeds))
    return tuple(space.best_so_far)


def at_budget(curve: tuple[float, ...], budget: int) -> float:
    """The best score a search had after `budget` evaluations; a search that stopped earlier keeps its last."""
    return curve[min(budget, len(curve)) - 1]


def _row(job: tuple[str, dict[str, dict[str, Any] | None]]) -> dict[str, Any]:
    line, episodes = job
    scenario = Scenario.from_dict(json.loads(json.loads(line)["scenario"]))
    campus = load_campus(scenario.campus)
    plans_of = {name: simulated_plans(scenario, episode) if episode else [] for name, episode in episodes.items()}
    curves = {GREEDY_START: search_from(campus, scenario, None, max(BUDGETS))}
    for name, plans in plans_of.items():
        curves[name] = search_from(campus, scenario, plans, max(BUDGETS))
        curves[name + THEN_GREEDY] = search_from(campus, scenario, plans, max(BUDGETS), then_greedy=True)
    row: dict[str, Any] = {"without_plans": [name for name, plans in plans_of.items() if not plans]}
    for start, curve in curves.items():
        row[start] = {budget: normalise(scenario, at_budget(curve, budget)) for budget in BUDGETS}
    return row


def _statistics(rows: list[dict[str, Any]], start: str, budget: int) -> dict[str, float]:
    """A start's mean score at a budget, and its mean lead over the greedy start on the same scenarios."""
    scores = [row[start][budget] for row in rows]
    leads = [row[start][budget] - row[GREEDY_START][budget] for row in rows]
    return {
        "score": mean(scores),
        "stderr": standard_error(scores),
        "lead_over_greedy": mean(leads),
        "lead_stderr": standard_error(leads),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", required=True, type=Path, help="The split's rows from ranplan.generate.")
    parser.add_argument(
        "--episodes", nargs="+", required=True, metavar="NAME=FILE", help="A planner's trajectory file."
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    planners = {name: first_episodes(path) for name, path in (item.split("=", 1) for item in args.episodes)}
    lines = args.scenarios.read_text().splitlines()
    jobs = [
        (line, {name: by_index.get(index) for name, by_index in planners.items()}) for index, line in enumerate(lines)
    ]
    with Pool(args.workers) as pool:
        rows = pool.map(_row, jobs, chunksize=2)

    starts = [GREEDY_START, *(name + suffix for name in planners for suffix in ("", THEN_GREEDY))]
    summary = {start: {str(budget): _statistics(rows, start, budget) for budget in BUDGETS} for start in starts}
    without_plans = {name: sum(name in row["without_plans"] for row in rows) for name in planners}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"scenarios": len(rows), "starts": summary, "started_by_greedy_instead": without_plans}, indent=2)
    )
    for start in starts:
        scores = "  ".join(f"{budget}: {summary[start][str(budget)]['score']:.3f}" for budget in BUDGETS)
        logger.info("%-16s %s", start, scores)


if __name__ == "__main__":
    main()
