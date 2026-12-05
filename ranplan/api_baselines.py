"""Joins the evals of API models on one split into one result file, each beside our own models' scores on the
scenarios that API model completed.

    python -m ranplan.api_baselines --split heldout \\
        --models openai/gpt-6.2-sol=<eval folder> deepseek/deepseek-v4.1-flash-1017=<eval folder> \\
        --ours "reported adapter=<eval folder>" "base model=<eval folder>" \\
        --note "First 100 held-out scenarios, one episode each, through OpenRouter." --out api-baselines.json

An episode the service cut off is left out of its model's score, never counted as zero.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from .report import GRADE_KEY, is_lost, mean, read_episodes, standard_error

logger = logging.getLogger(__name__)

# How much of a lost episode's error is kept as its reason.
REASON_LENGTH = 60


def named_folders(items: list[str]) -> dict[str, Path]:
    return {name: Path(folder) for name, folder in (item.split("=", 1) for item in items)}


def model_row(episodes: list[dict[str, Any]], ours: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """One API model's score over the episodes it completed, and each of our models' mean reward over every
    episode of the same scenarios."""
    completed = [episode for episode in episodes if not is_lost(episode)]
    scenarios = {episode["index"] for episode in completed}
    rewards = [episode["reward"] for episode in completed]
    grades = [episode["info"][GRADE_KEY] for episode in completed]
    reasons = Counter(str(episode.get("generation_error"))[:REASON_LENGTH] for episode in episodes if is_lost(episode))
    return {
        "episodes": len(episodes),
        "completed": len(completed),
        "lost": dict(reasons),
        "score": mean(rewards),
        "score_stderr": standard_error(rewards),
        "violated": sum(bool(grade["violations"]) for grade in grades),
        "completion_tokens_per_episode": round(mean([episode["stats"]["completion_tokens"] for episode in completed])),
        "same_scenarios": {
            name: _score(
                [episode["reward"] for episode in own if episode["index"] in scenarios and not is_lost(episode)]
            )
            for name, own in ours.items()
        },
    }


def _score(rewards: list[float]) -> dict[str, Any]:
    return {"episodes": len(rewards), "score": mean(rewards), "score_stderr": standard_error(rewards)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--models", nargs="+", required=True, metavar="MODEL=FOLDER", help="An API model's eval.")
    parser.add_argument("--ours", nargs="*", default=[], metavar="NAME=FOLDER", help="An eval of one of our models.")
    parser.add_argument("--note", default="", help="How the API evals were run.")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    ours = {name: read_episodes(folder / f"{args.split}.jsonl") for name, folder in named_folders(args.ours).items()}
    models = {
        model: model_row(read_episodes(folder / f"{args.split}.jsonl"), ours)
        for model, folder in named_folders(args.models).items()
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"note": args.note, "split": args.split, "models": models}, indent=1))
    for model, row in models.items():
        logger.info(
            "%-40s %d of %d  %.3f +/- %.3f",
            model,
            row["completed"],
            row["episodes"],
            row["score"],
            row["score_stderr"],
        )


if __name__ == "__main__":
    main()
