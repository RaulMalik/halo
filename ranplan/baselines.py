"""Classical optimisers on a scenario file, each at fixed budgets of simulator evaluations.

    python -m ranplan.baselines --data data/scenarios/heldout.jsonl --out /tmp/baselines-heldout.json

Scores use the same scale as the model eval: 0 is a random plan, 1 is my reference optimiser. A search
charges nothing for its evaluations here, so these numbers are the ceiling each method reaches at a
budget; the planner model pays 0.2 points per run inside its six.
"""

from __future__ import annotations

import argparse
import json
import logging
from multiprocessing import Pool
from pathlib import Path

from .campus import load_campus
from .report import mean, standard_error
from .scenario import Scenario
from .search import run_search
from .session import normalise

logger = logging.getLogger(__name__)

BUDGETS = {"random": (6, 60, 600), "greedy": (60, 600), "genetic": (60, 600, 3000)}
REPEATS = 3


def _scores(scenario_json: str) -> dict[str, float]:
    scenario = Scenario.from_dict(json.loads(scenario_json))
    campus = load_campus(scenario.campus)
    row = {}
    for method, budgets in BUDGETS.items():
        for budget in budgets:
            runs = [run_search(campus, scenario, method, budget, seed=repeat).score for repeat in range(REPEATS)]
            row[f"{method}@{budget}"] = mean([normalise(scenario, score) for score in runs])
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="A <split>.jsonl file from ranplan.generate.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    scenarios = [json.loads(line)["scenario"] for line in args.data.open()]
    with Pool(args.workers) as pool:
        rows = pool.map(_scores, scenarios, chunksize=2)

    summary = {
        name: {"score": mean([row[name] for row in rows]), "stderr": standard_error([row[name] for row in rows])}
        for name in rows[0]
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"scenarios": len(rows), "methods": summary}, indent=2))
    for name, stats in summary.items():
        logger.info("%-14s %.3f +/- %.3f", name, stats["score"], stats["stderr"])


if __name__ == "__main__":
    main()
