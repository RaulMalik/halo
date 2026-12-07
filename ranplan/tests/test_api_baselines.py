from ranplan.api_baselines import model_row
from ranplan.report import GRADE_KEY, standard_error


def episode(index, normalised, tokens=100, error=None, violations=()):
    grade = {"submitted": True, "normalised": normalised, "violations": list(violations), "simulations": 6, "masts": 2}
    return {
        "index": index,
        "reward": normalised,
        "generation_error": error,
        "stats": {"completion_tokens": tokens},
        "info": {} if error else {GRADE_KEY: grade},
    }


def test_a_lost_episode_is_left_out_and_our_models_are_scored_on_the_same_scenarios():
    api = [episode(0, 0.8), episode(1, 0.0, error="RateLimitError: 429"), episode(2, 0.9, violations=["x"])]
    ours = {"reported": [episode(0, 0.9), episode(0, 0.7), episode(1, 1.0), episode(2, 0.5), episode(2, 0.5)]}
    row = model_row(api, ours)
    assert (row["episodes"], row["completed"], row["violated"]) == (3, 2, 1)
    assert row["score"] == 0.4 and row["lost"] == {"RateLimitError: 429": 1}
    same = row["same_scenarios"]["reported"]
    assert same["episodes"] == 4 and abs(same["score"] - 0.65) < 1e-12
    # Two scenarios, with means 0.8 and 0.5.
    assert abs(same["score_stderr"] - standard_error([0.8, 0.5])) < 1e-12
    # Our lead per scenario: 0.8 - 0.8 on the first, and 0.5 - 0 on the one whose API plan broke a restriction.
    assert abs(same["lead"] - 0.25) < 1e-12 and abs(same["lead_stderr"] - standard_error([0.0, 0.5])) < 1e-12


def test_a_reward_below_zero_for_running_out_of_turns_scores_zero_as_in_the_eval_summary():
    spent = episode(0, 0.0)
    spent["reward"] = -0.1
    assert model_row([spent, episode(1, 0.6)], {})["score"] == 0.3
