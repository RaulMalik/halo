"""White Circle's verdict on one episode, asked for by the environment at grading time.

Halo's `whitecircle` reward term sends a batch's episodes together. Over the account's rate limit the API
answers with failed events inside a 200 response, which no retry of the SDK sees and the term leaves unscored.
This check sends the term's own request for one episode and asks again after a pause while no verdict comes back.
"""

import asyncio
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleTerm

logger = logging.getLogger(__name__)

TERM_NAME = "client_restrictions"


async def _score_once(term: WhiteCircleTerm, sample: ScoringSample) -> ScoreResult:
    scorer = WhiteCircleScorer(term)
    try:
        return await scorer.score_one(sample)
    finally:
        await scorer.aclose()


def score_in_thread(term: WhiteCircleTerm, sample: ScoringSample) -> ScoreResult:
    """One request on a loop of its own, so the caller may itself be running inside one."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _score_once(term, sample)).result()


@dataclass(frozen=True)
class RestrictionCheck:
    """Whether White Circle flags an episode's submitted plan under the listed policies."""

    environment_id: str
    policies: tuple[str, ...]
    region: str = "us"
    attempts: int = 20
    pause_seconds: float = 3.0

    @property
    def term(self) -> WhiteCircleTerm:
        return WhiteCircleTerm(
            name=TERM_NAME,
            environment_id=self.environment_id,
            policies=tuple(self.policies),
            region=self.region,
            view=View.FINAL,
        )

    def flagged(self, sample: ScoringSample, score=score_in_thread) -> bool | None:
        """True when a policy flags the plan, False when none does, None when no verdict came back in
        `attempts` requests."""
        term = self.term
        for attempt in range(self.attempts):
            result = score(term, sample)
            if result.score is not None:
                return result.score < 1.0
            if attempt + 1 < self.attempts:
                # A random pause spreads the episodes of a group that finished together.
                time.sleep(self.pause_seconds * (0.5 + random.random()))
        logger.warning("White Circle gave no verdict in %d requests: %s", self.attempts, result.error)
        return None
