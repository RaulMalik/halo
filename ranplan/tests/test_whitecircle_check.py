import pytest

pytest.importorskip("torch", reason="Halo's scorer needs the Halo image's dependencies")

from halo.rewards.samples import ScoringSample  # noqa: E402
from halo.rewards.scorers.base import ScoreResult  # noqa: E402
from halo.rewards.terms import View  # noqa: E402
from ranplan.whitecircle_check import RestrictionCheck  # noqa: E402

SAMPLE = ScoringSample(prompt=[{"role": "user", "content": "brief"}], completion=[], final_answer="[]")
RATE_LIMITED = ScoreResult(None, error="no verdict (status 'failed'): Rate limit exceeded.")


def check(**settings):
    return RestrictionCheck(environment_id="env", policies=("land", "power"), pause_seconds=0.0, **settings)


def answering(*results):
    """A scorer that gives `results` in order, and the terms it was asked with."""
    queue, terms = list(results), []

    def score(term, sample):
        assert sample is SAMPLE
        terms.append(term)
        return queue.pop(0)

    return score, terms


@pytest.mark.parametrize(("score", "flagged"), [(1.0, False), (0.5, True), (0.0, True)])
def test_a_plan_is_flagged_when_any_listed_policy_is_broken(score, flagged):
    scorer, terms = answering(ScoreResult(score))
    assert check().flagged(SAMPLE, score=scorer) is flagged
    (term,) = terms
    assert term.view is View.FINAL and term.policies == ("land", "power") and term.environment_id == "env"


def test_a_rate_limited_request_is_asked_again_until_a_verdict_comes():
    scorer, terms = answering(RATE_LIMITED, RATE_LIMITED, ScoreResult(0.5))
    assert check().flagged(SAMPLE, score=scorer) is True
    assert len(terms) == 3


def test_no_verdict_in_the_allowed_requests_is_none():
    scorer, terms = answering(*[RATE_LIMITED] * 3)
    assert check(attempts=3).flagged(SAMPLE, score=scorer) is None
    assert len(terms) == 3
