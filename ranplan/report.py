"""Turns the trajectory files an eval writes into the numbers I report: one row per split.

The headline `score` is the normalised score of the submitted plan (0 = a random plan, 1 = my reference
optimiser), counted as 0 when nothing was submitted or the plan breaks a client restriction. Its standard error
is taken over scenarios: the episodes of one scenario are not independent draws.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

GRADE_KEY = "plan_grade"


def read_episodes(path: str | Path) -> list[dict[str, Any]]:
    """The episode records of one trajectory file, without its meta line."""
    episodes = []
    with Path(path).open() as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("type") == "episode":
                episodes.append(record)
    return episodes


def is_lost(episode: dict[str, Any]) -> bool:
    """Whether the driver lost the episode: the endpoint failed one of its requests, or no grade came back."""
    return bool(episode.get("generation_error")) or (episode.get("info") or {}).get(GRADE_KEY) is None


def episode_score(episode: dict[str, Any]) -> float:
    """A graded episode's score: its plan's normalised score, or 0 when the plan breaks a restriction."""
    grade = episode["info"][GRADE_KEY]
    return 0.0 if grade["violations"] else grade["normalised"]


def scenario_standard_error(episodes: list[dict[str, Any]]) -> float:
    """The standard error of the mean score of graded episodes, over the means of their scenarios. An episode
    without a scenario index counts as a scenario of its own."""
    by_scenario: dict[Any, list[float]] = defaultdict(list)
    for position, episode in enumerate(episodes):
        by_scenario[episode.get("index", ("episode", position))].append(episode_score(episode))
    return standard_error([mean(scores) for scores in by_scenario.values()])


def summarise(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Means over graded episodes. An episode the driver lost is counted apart, never as a zero."""
    kept = [e for e in episodes if not is_lost(e)]
    graded = [e["info"][GRADE_KEY] for e in kept]
    lost = len(episodes) - len(graded)
    if not graded:
        return {"episodes": 0, "lost": lost}

    submitted = [g for g in graded if g["submitted"]]
    return {
        "episodes": len(graded),
        "lost": lost,
        "score": mean([episode_score(e) for e in kept]),
        "score_stderr": scenario_standard_error(kept),
        "physics_score": mean([g["normalised"] for g in graded]),
        "submitted": len(submitted) / len(graded),
        "violated": mean([float(bool(g["violations"])) for g in submitted]) if submitted else 0.0,
        "simulations": mean([g["simulations"] for g in graded]),
        "masts": mean([g["masts"] for g in submitted]) if submitted else 0.0,
    }


def summarise_by_group(episodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        groups[str(episode.get("group"))].append(episode)
    return {name: summarise(members) for name, members in sorted(groups.items())}


def format_table(rows: dict[str, dict[str, Any]]) -> str:
    header = (
        f"{'split':<10}{'n':>6}{'score':>9}{'+/-':>7}{'physics':>9}{'submit':>8}{'violate':>9}{'sims':>6}{'masts':>7}"
    )
    lines = [header]
    for name, row in rows.items():
        if not row["episodes"]:
            lines.append(f"{name:<10}{0:>6}  no graded episode ({row['lost']} lost)")
            continue
        lines.append(
            f"{name:<10}{row['episodes']:>6}{row['score']:>9.3f}{row['score_stderr']:>7.3f}"
            f"{row['physics_score']:>9.3f}{row['submitted']:>8.2f}{row['violated']:>9.2f}"
            f"{row['simulations']:>6.1f}{row['masts']:>7.1f}"
        )
    return "\n".join(lines)


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def standard_error(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    centre = mean(values)
    variance = sum((v - centre) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))
