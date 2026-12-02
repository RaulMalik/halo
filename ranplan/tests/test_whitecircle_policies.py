import json
from pathlib import Path

import pytest

pytest.importorskip("whitecircle")

from ranplan.whitecircle_selectors import policy_names  # noqa: E402

POLICY_FILE = Path(__file__).resolve().parents[1] / "whitecircle" / "policies.json"


def test_the_policy_file_names_each_policy_once_and_states_both_marks():
    names = policy_names(POLICY_FILE)
    assert len(names) == len(set(names)) > 0
    text = POLICY_FILE.read_text()
    # The policies read the marks the brief puts on a restricted site's own line.
    assert "PROTECTED LAND: do not build" in text
    assert "POWER LIMIT: at most N dBm" in text


def test_every_policy_has_rules_both_ways():
    for policies in json.loads(POLICY_FILE.read_text()).values():
        for policy in policies:
            assert policy["flagged_content"] and policy["allowed_content"], policy["name"]
