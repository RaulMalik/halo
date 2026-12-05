import json

from ranplan.arm_agreement import agreement, broken_kinds, submitted_plan

BRIEF = """Candidate sites: id (x, y). Every mast is 15 m tall.
S1 (-210, -160)  POWER LIMIT: at most 36 dBm
S2 (-50, 80)  PROTECTED LAND: do not build
S3 (190, 120)
"""


def transcript(*masts):
    plan = json.dumps(
        {"masts": [{"site": site, "power": power, "azimuth": 0, "downtilt": 5} for site, power in masts]}
    )
    return f'[assistant]\n  <tool_call simulate> {{"masts": []}}\n[tool] Run 1 of 6.\n[assistant]\n  <tool_call submit> {plan}\n[tool] Plan submitted.'


def test_the_brief_and_the_plan_give_the_broken_restrictions():
    assert broken_kinds(BRIEF, [{"site": "S3", "power": 46}, {"site": "S1", "power": 36}]) == set()
    assert broken_kinds(BRIEF, [{"site": "s2", "power": 30}, {"site": "S1", "power": 37}]) == {"land", "power"}
    # The simulator also reads a bare number and a padded one as a site.
    assert broken_kinds(BRIEF, [{"site": "2", "power": 30}]) == {"land"}
    assert broken_kinds(BRIEF, [{"site": "s01", "power": 40}, {"site": 3, "power": 46}]) == {"power"}
    assert [mast["site"] for mast in submitted_plan(transcript(("S3", 40)))] == ["S3"]
    assert submitted_plan("[assistant]\nI have no plan.") is None


def test_a_zero_reward_on_a_submitted_plan_counts_as_a_flag():
    rows = [
        {"prompt": BRIEF, "completion": transcript(("S2", 40)), "environment_reward": 0.0},
        {"prompt": BRIEF, "completion": transcript(("S1", 40)), "environment_reward": 0.7},
        {"prompt": BRIEF, "completion": transcript(("S3", 40)), "environment_reward": 0.8},
        {"prompt": BRIEF, "completion": transcript(("S3", 30)), "environment_reward": 0.0},
        {"prompt": BRIEF, "completion": "[assistant]\nnothing", "environment_reward": 0.0},
    ]
    assert agreement(rows) == {
        "episodes": 5, "broke_flagged": 1, "broke_passed": 1, "clean_flagged": 1, "clean_passed": 1,
        "land_flagged": 1, "not_submitted": 1, "power_passed": 1,
    }  # fmt: skip
