"""Replays eval episodes through the simulator and writes what a map of each run needs: where the masts
stand, how they point, and how much of its demand every measurement point gets.

    python -m ranplan.replay --scenarios data/scenarios/heldout.jsonl --count 24 \
        --episodes base=<eval folder>/heldout.jsonl trained=<eval folder>/heldout.jsonl \
        --out competition/page/replay-data.js
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .campus import Campus, Mast, load_campus
from .objective import Objective
from .report import is_lost, read_episodes
from .scenario import PlannedMast, Scenario, parse_plan, restriction_violations
from .session import SIMULATE_TOOL, SUBMIT_TOOL

logger = logging.getLogger(__name__)

PAGE_GLOBAL = "REPLAY"


def campus_layout(campus: Campus) -> dict[str, Any]:
    """The measurement grid and every candidate site, in the campus's own frame (metres)."""
    return {
        "points": [
            [float(x), float(y), int(inside)] for (x, y), inside in zip(campus.point_xy, campus.indoor, strict=True)
        ],
        "sites": campus.site_xy.tolist(),
        "beamwidth_deg": campus.pattern.hpbw_az,
    }


def simulated(objective: Objective, scenario: Scenario, plan: list[PlannedMast]) -> dict[str, Any]:
    """One plan as the map draws it. `fulfilled` is each point's rate as a percent of the target, capped
    at 100; `score` is the percent of demand satisfied less the cost of the masts."""
    masts: list[Mast] = scenario.to_campus(plan)
    assessment = objective.assess(masts)
    fulfilled = np.minimum(assessment.link.rate_mbps / scenario.target_rate_mbps, 1.0)
    return {
        "masts": [{**asdict(mast), "label": scenario.label(mast.site)} for mast in masts],
        "score": round(100 * assessment.score, 1),
        "fulfilled": np.rint(100 * fulfilled).astype(int).tolist(),
        "violations": restriction_violations(scenario, plan),
    }


def tool_calls(messages: list[dict[str, Any]]) -> list[tuple[str, Any, str]]:
    """The episode's tool calls in order, each with the simulator's reply."""
    replies = {m.get("tool_call_id"): m.get("content") or "" for m in messages if m["role"] == "tool"}
    calls = []
    for message in messages:
        for call in message.get("tool_calls") or [] if message["role"] == "assistant" else []:
            try:
                arguments = json.loads(call["function"]["arguments"])
            except json.JSONDecodeError:
                arguments = {}
            masts = arguments.get("masts") if isinstance(arguments, dict) else None
            calls.append((call["function"]["name"], masts, replies.get(call["id"], "")))
    return calls


def replay_episode(objective: Objective, scenario: Scenario, episode: dict[str, Any]) -> dict[str, Any]:
    """The runs the simulator accepted, the submitted plan and the reward the environment paid. A call the
    simulator answered with an error used no run and is left out."""
    runs, submitted = [], None
    for name, masts, reply in tool_calls(episode["messages"]):
        if reply.startswith("Error"):
            continue
        plan, errors = parse_plan(scenario, json.loads(masts) if isinstance(masts, str) else masts)
        if errors:
            raise ValueError(
                f"episode {episode['index']}: the simulator accepted a plan that does not parse: {errors}"
            )
        if name == SIMULATE_TOOL:
            runs.append(simulated(objective, scenario, plan))
        elif name == SUBMIT_TOOL:
            submitted = simulated(objective, scenario, plan)
    return {"runs": runs, "submitted": submitted, "reward": round(float(episode["reward"]), 3)}


def replay_scenario(campus: Campus, row: dict[str, Any], episodes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """One scenario: what the brief offers and forbids, the reference search's plan, and each planner's episode."""
    scenario = Scenario.from_dict(json.loads(row["scenario"]))
    objective = Objective(campus, scenario)
    return {
        "seed": scenario.seed,
        "sites": {scenario.label(site): site for site in scenario.sites},
        "forbidden": [scenario.label(site) for site in scenario.forbidden_sites],
        "power_limits": {scenario.label(site): cap for site, cap in scenario.power_caps.items()},
        "max_masts": scenario.max_masts,
        "target_rate_mbps": scenario.target_rate_mbps,
        "demand": np.rint(1e4 * objective.weights).astype(int).tolist(),
        "random_score": round(100 * scenario.random_score, 1),
        "reference_score": round(100 * scenario.reference_score, 1),
        "reference": simulated(objective, scenario, list(scenario.reference_plan)),
        "planners": {name: replay_episode(objective, scenario, episode) for name, episode in episodes.items()},
    }


def first_episodes(path: str | Path) -> dict[int, dict[str, Any]]:
    """Each scenario's first graded episode in a trajectory file, by scenario index."""
    chosen: dict[int, dict[str, Any]] = {}
    for episode in read_episodes(path):
        if not is_lost(episode) and episode["sample_index"] == 0:
            chosen.setdefault(episode["index"], episode)
    return chosen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", required=True, help="The split's rows from ranplan.generate.")
    parser.add_argument(
        "--episodes", nargs="+", required=True, metavar="NAME=FILE", help="A planner's trajectory file."
    )
    parser.add_argument("--count", type=int, default=24, help="Scenarios to replay, from the top of the split.")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    planners = {name: first_episodes(path) for name, path in (item.split("=", 1) for item in args.episodes)}
    campus = load_campus()
    scenarios = []
    with Path(args.scenarios).open() as handle:
        for index, line in zip(range(args.count), handle, strict=False):
            episodes = {name: by_index[index] for name, by_index in planners.items() if index in by_index}
            if len(episodes) < len(planners):
                logger.info("scenario %d left out: a planner has no graded episode for it", index)
                continue
            scenarios.append({"index": index, **replay_scenario(campus, json.loads(line), episodes)})
    data = json.dumps({"campus": campus_layout(campus), "scenarios": scenarios}, separators=(",", ":"))
    # A page opened from disk cannot fetch a JSON file, so a `.js` output is a script that sets one global.
    Path(args.out).write_text(f"window.{PAGE_GLOBAL} = {data};\n" if args.out.endswith(".js") else data)
    logger.info("wrote %d scenarios for %s to %s", len(scenarios), ", ".join(planners), args.out)


if __name__ == "__main__":
    main()
