from ranplan.report import standard_error, summarise


def episode(normalised=None, violations=(), generation_error=None, submitted=True, index=None):
    grade = None
    if normalised is not None:
        grade = {
            "submitted": submitted,
            "normalised": normalised,
            "violations": list(violations),
            "simulations": 6,
            "masts": 3,
        }
    record = {"type": "episode", "generation_error": generation_error, "info": {"plan_grade": grade}}
    return record if index is None else {**record, "index": index}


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


def test_the_standard_error_is_over_scenarios_not_over_their_episodes():
    rows = [
        episode(score, index=index)
        for index, scores in enumerate([(0.9, 0.9, 0.9), (0.5, 0.5, 0.5)])
        for score in scores
    ]
    summary = summarise(rows)
    assert abs(summary["score"] - 0.7) < 1e-12
    # Three identical episodes of a scenario carry what one does: two scenario means, 0.9 and 0.5.
    assert abs(summary["score_stderr"] - standard_error([0.9, 0.5])) < 1e-12
    assert summary["score_stderr"] > standard_error([0.9] * 3 + [0.5] * 3)
