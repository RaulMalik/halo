"""How close the scenarios of an eval split come to the training scenarios.

    python -m ranplan.overlap --train data/scenarios-extra/train-0-7999.jsonl \\
        --eval data/scenarios/heldout.jsonl data/scenarios/novel.jsonl --out overlap.json

Every brief follows one template, so two briefs always share their fixed lines. What can repeat is the task:
the candidate sites, the client's restrictions and the demand. For each eval scenario this finds the training
scenario with the most sites in common and the training brief with the most lines in common.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

logger = logging.getLogger(__name__)

# A line that this share of the training briefs holds is part of the template.
TEMPLATE_SHARE = 0.5


def read_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        with path.open() as handle:
            rows.extend({**row, "scenario": json.loads(row["scenario"])} for row in map(json.loads, handle))
    return rows


def task(scenario: dict[str, Any]) -> tuple:
    """What a scenario asks, apart from its demand and its coordinate frame."""
    caps = tuple(sorted((int(site), cap) for site, cap in scenario["power_caps"].items()))
    return frozenset(scenario["sites"]), frozenset(scenario["forbidden_sites"]), caps, scenario["max_masts"]


def jaccard(left: frozenset, right: frozenset) -> float:
    return len(left & right) / len(left | right)


def closeness(eval_rows: list[dict[str, Any]], train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts of repeated prompts, site sets and tasks, and for each eval scenario its nearest training scenario
    by shared sites and by shared brief lines that are not template."""
    train_prompts = {row["prompt"] for row in train_rows}
    train_sites = [frozenset(row["scenario"]["sites"]) for row in train_rows]
    train_tasks = {task(row["scenario"]) for row in train_rows}
    line_counts = Counter(line for row in train_rows for line in set(row["prompt"].splitlines()))
    template = {line for line, count in line_counts.items() if count >= TEMPLATE_SHARE * len(train_rows)}
    train_lines = [frozenset(row["prompt"].splitlines()) - template for row in train_rows]

    nearest_sites, nearest_lines = [], []
    for row in eval_rows:
        sites = frozenset(row["scenario"]["sites"])
        lines = frozenset(row["prompt"].splitlines()) - template
        nearest_sites.append(max(jaccard(sites, other) for other in train_sites))
        nearest_lines.append(max(len(lines & other) for other in train_lines) / len(lines))
    return {
        "scenarios": len(eval_rows),
        "training_scenarios": len(train_rows),
        "same_prompt": sum(row["prompt"] in train_prompts for row in eval_rows),
        "same_site_set": sum(frozenset(row["scenario"]["sites"]) in set(train_sites) for row in eval_rows),
        "same_sites_restrictions_and_mast_limit": sum(task(row["scenario"]) in train_tasks for row in eval_rows),
        "nearest_site_set_jaccard": {"median": median(nearest_sites), "max": max(nearest_sites)},
        "nearest_brief_shared_lines": {"median": median(nearest_lines), "max": max(nearest_lines)},
        "template_lines": len(template),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs="+", required=True, type=Path, help="Training scenario files.")
    parser.add_argument("--eval", nargs="+", required=True, type=Path, help="Eval scenario files, one per split.")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    train_rows = read_rows(args.train)
    report = {path.stem: closeness(read_rows([path]), train_rows) for path in args.eval}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    for split, row in report.items():
        logger.info("%s: %s", split, json.dumps({key: value for key, value in row.items() if key != "scenarios"}))


if __name__ == "__main__":
    main()
