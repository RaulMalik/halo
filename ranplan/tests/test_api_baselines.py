from ranplan.api_baselines import model_row
from ranplan.report import GRADE_KEY


def episode(index, reward, tokens=100, error=None, violations=()):
    return {
        "index": index,
        "reward": reward,
        "generation_error": error,
        "stats": {"completion_tokens": tokens},
        "info": {} if error else {GRADE_KEY: {"violations": list(violations)}},
    }


def test_a_lost_episode_is_left_out_and_our_models_are_scored_on_the_same_scenarios():
    api = [episode(0, 0.8), episode(1, 0.0, error="RateLimitError: 429"), episode(2, 0.0, violations=["x"])]
    ours = {"reported": [episode(0, 0.9), episode(0, 0.7), episode(1, 1.0), episode(2, 0.5)]}
    row = model_row(api, ours)
    assert (row["episodes"], row["completed"], row["violated"]) == (3, 2, 1)
    assert row["score"] == 0.4 and row["lost"] == {"RateLimitError: 429": 1}
    assert row["same_scenarios"]["reported"]["episodes"] == 3
    assert abs(row["same_scenarios"]["reported"]["score"] - 0.7) < 1e-12
