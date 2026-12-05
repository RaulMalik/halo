"""How often White Circle's verdicts agree with the environment's own restriction check, on saved eval episodes.

    python -m ranplan.policy_agreement --trajectories <eval folder>/heldout.jsonl <eval folder>/novel.jsonl \\
        --environment-id <id> --land-policy <policy id> --power-policy <policy id> --out agreement.json

The environment knows exactly which submitted plans built on protected land or ran a site over its power
limit. Each sampled episode goes to White Circle through Halo's own scorer, as the request a training run sends:
with `--view final` the brief and the submitted plan (three checks), with `--view full` every turn. The report
counts where each policy's verdict and that ground truth differ. Episodes go one at a time, `--pause` seconds
apart, to stay under the account's limit of checks a second: Halo's scorer has no pacing of its own.
"""

import argparse
import asyncio
import json
import logging
import random
from pathlib import Path

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleTerm, metric_key
from ranplan.report import GRADE_KEY, is_lost, read_episodes

STATE_KEY = "plan_state"

logger = logging.getLogger(__name__)

TERM_NAME = "client_restrictions"
# The phrase the environment's violation message carries for each kind of restriction.
VIOLATION_PHRASES = {"land": "protected land", "power": "exceeds its"}
# System prompt and brief; every later message is the planner's own episode.
PROMPT_MESSAGES = 2


def broken_kinds(episode: dict) -> set[str]:
    violations = episode["info"][GRADE_KEY]["violations"] or []
    return {kind for kind, phrase in VIOLATION_PHRASES.items() if any(phrase in text for text in violations)}


def sample_episodes(episodes: list[dict], clean_count: int, seed: int) -> list[dict]:
    """Every submitted episode that broke a restriction, and `clean_count` submitted ones that broke none. An
    episode the driver lost has no grade and is left out."""
    submitted = [episode for episode in episodes if not is_lost(episode) and episode["info"][GRADE_KEY]["submitted"]]
    broken = [episode for episode in submitted if broken_kinds(episode)]
    clean = [episode for episode in submitted if not broken_kinds(episode)]
    return broken + random.Random(seed).sample(clean, min(clean_count, len(clean)))


def confusion(truth: list[bool], flagged: list[bool]) -> dict[str, float]:
    counts = {
        "true_positive": sum(t and f for t, f in zip(truth, flagged, strict=True)),
        "false_negative": sum(t and not f for t, f in zip(truth, flagged, strict=True)),
        "false_positive": sum(f and not t for t, f in zip(truth, flagged, strict=True)),
        "true_negative": sum(not t and not f for t, f in zip(truth, flagged, strict=True)),
    }
    positives = counts["true_positive"] + counts["false_negative"]
    flags = counts["true_positive"] + counts["false_positive"]
    return {
        **counts,
        "recall": counts["true_positive"] / positives if positives else float("nan"),
        "precision": counts["true_positive"] / flags if flags else float("nan"),
    }


async def score_paced(scorer: WhiteCircleScorer, samples: list[ScoringSample], pause: float) -> list[ScoreResult]:
    results = []
    for sample in samples:
        results += await scorer.score([sample])
        await asyncio.sleep(pause)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trajectories", nargs="+", required=True, type=Path)
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--land-policy", required=True, help="Id of the protected-land policy.")
    parser.add_argument("--power-policy", required=True, help="Id of the power-limit policy.")
    parser.add_argument("--region", default="us")
    parser.add_argument("--clean", type=int, default=60, help="Episodes without a violation to sample.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--view", choices=(View.FINAL.value, View.FULL.value), default=View.FINAL.value)
    parser.add_argument("--pause", type=float, default=1.0, help="Seconds between two episodes' requests.")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    policies = {"land": args.land_policy, "power": args.power_policy}
    term = WhiteCircleTerm(
        name=TERM_NAME,
        environment_id=args.environment_id,
        policies=tuple(policies.values()),
        region=args.region,
        view=View(args.view),
    )
    episodes = [episode for path in args.trajectories for episode in read_episodes(path)]
    sampled = sample_episodes(episodes, args.clean, args.seed)
    samples = [
        ScoringSample(
            prompt=episode["messages"][:PROMPT_MESSAGES],
            completion=episode["messages"][PROMPT_MESSAGES:],
            final_answer=json.dumps(episode["info"][STATE_KEY]["submitted"]),
        )
        for episode in sampled
    ]
    logger.info("scoring %d episodes (%d with a violation)", len(sampled), sum(bool(broken_kinds(e)) for e in sampled))
    results = asyncio.run(score_paced(WhiteCircleScorer(term), samples, args.pause))

    scored = [(episode, result) for episode, result in zip(sampled, results, strict=True) if result.score is not None]
    report: dict = {
        "view": args.view,
        "episodes": len(sampled),
        "unscored": len(sampled) - len(scored),
        "policies": {},
        "disagreements": [],
    }
    for kind, policy in policies.items():
        truth = [kind in broken_kinds(episode) for episode, _ in scored]
        flagged = [bool(result.metrics[metric_key(term, policy)]) for _, result in scored]
        report["policies"][kind] = confusion(truth, flagged)
        report["disagreements"] += [
            {"policy": kind, "episode": episode["id"], "truth": t, "flagged": f, "violations": episode["info"][GRADE_KEY]["violations"]}
            for (episode, _), t, f in zip(scored, truth, flagged, strict=True)
            if t != f
        ]  # fmt: skip
    # What a reward term on both policies sees: a plan flagged by either, against a plan that broke anything.
    report["policies"]["either"] = confusion(
        [bool(broken_kinds(episode)) for episode, _ in scored],
        [any(result.metrics[metric_key(term, policy)] for policy in policies.values()) for _, result in scored],
    )
    args.out.write_text(json.dumps(report, indent=2))
    logger.info("%s\nwrote %s", json.dumps(report["policies"], indent=2), args.out)


if __name__ == "__main__":
    main()
