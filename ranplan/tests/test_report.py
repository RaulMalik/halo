from ranplan.report import summarise


def episode(normalised=None, violations=(), generation_error=None, submitted=True):
    grade = None
    if normalised is not None:
        grade = {
            "submitted": submitted,
            "normalised": normalised,
            "violations": list(violations),
            "simulations": 6,
            "masts": 3,
        }
    return {"type": "episode", "generation_error": generation_error, "info": {"plan_grade": grade}}


def test_an_episode_the_endpoint_failed_is_lost_not_scored_as_zero():
    rows = [
        episode(0.8),
        episode(0.6),
        episode(0.0, generation_error="RateLimitError: 429", submitted=False),
        episode(None),
    ]
    summary = summarise(rows)
    assert summary["episodes"] == 2 and summary["lost"] == 2
    assert summary["score"] == 0.7


def test_a_plan_that_breaks_a_restriction_scores_zero_and_keeps_its_physics():
    summary = summarise([episode(0.9, violations=["S3 is protected land"]), episode(0.5)])
    assert summary["score"] == 0.25
    assert summary["physics_score"] == 0.7
    assert summary["violated"] == 0.5
