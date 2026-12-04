import json
import re

import pytest

# The export reads the .env through `ranplan.modal_secrets`, which imports Modal.
pytest.importorskip("modal")

from ranplan.session_logs import (  # noqa: E402
    DROPPED_NOTE,
    IMAGE_NOTE,
    LISTED_NOTE,
    OTHER_PROJECT_NOTE,
    PASTED_NOTE,
    PRIVATE_TOOL_NOTE,
    REVIEW_NOTE,
    Redactor,
    export_session,
    kept_block,
    kept_record,
    project_folder,
)

SECRET = "k3y-value-0123456789"


def test_secrets_tokens_and_addresses_are_replaced_and_code_is_left_alone():
    redactor = Redactor({"MISTRAL_API_KEY": SECRET, "SHORT": "abc"})
    text = (
        f"export KEY={SECRET}; token hf_{'a' * 34}; https://x.test/unlock?code=ABCDEFGH1234&next=1 "
        "mail someone@whitecircle.com or noreply@anthropic.com or anna@example.com\n@app.function\n@pytest.fixture abc"
    )
    cleaned = redactor.text(text)
    assert SECRET not in cleaned and "hf_aaaa" not in cleaned and "ABCDEFGH1234" not in cleaned
    assert "[REDACTED MISTRAL_API_KEY]" in cleaned and "?code=[REDACTED]&next=1" in cleaned
    assert "someone@whitecircle.com" not in cleaned and "[e-mail address removed]" in cleaned
    assert "noreply@anthropic.com" in cleaned and "anna@example.com" in cleaned
    assert "\n@app.function\n@pytest.fixture abc" in cleaned
    assert redactor.counts[".env MISTRAL_API_KEY"] == 1 and redactor.counts["e-mail address"] == 1


def test_a_harness_record_is_dropped_and_a_message_keeps_only_its_conversation():
    assert kept_record({"type": "api-request", "params": {"x": 1}}, {}) is None
    record = {
        "type": "assistant",
        "uuid": "u1",
        "accountUuid": "private",
        "toolUseResult": {"stdout": "copy"},
        "message": {
            "role": "assistant",
            "model": "claude-fable-5-2",
            "usage": {"input_tokens": 1},
            "content": [
                {"type": "thinking", "thinking": "plan", "signature": "sig"},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}, "caller": {}},
            ],
        },
    }
    kept = kept_record(record, {})
    assert kept == {
        "type": "assistant",
        "uuid": "u1",
        "message": {
            "role": "assistant",
            "model": "claude-fable-5-2",
            "content": [
                {"type": "thinking", "thinking": "plan"},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
            ],
        },
    }


def test_browser_calls_their_results_and_images_are_removed(tmp_path):
    browse = {"type": "tool_use", "id": "b1", "name": "mcp__claude-in-chrome__get_page_text", "input": {"tabId": 7}}
    records = [
        {"type": "assistant", "message": {"role": "assistant", "content": [browse]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "b1", "content": [{"type": "text", "text": "the inbox"}]},
            {"type": "tool_result", "tool_use_id": "r1", "content": [
                {"type": "text", "text": "a file"}, {"type": "image", "source": {"data": "AAAA"}}]},
            {"type": "image", "source": {"data": "BBBB"}},
        ]}},
        {"type": "file-history-snapshot", "snapshot": {"the inbox": 1}},
    ]  # fmt: skip
    source, target = tmp_path / "session.jsonl", tmp_path / "out.jsonl"
    source.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    assert export_session(source, target, Redactor({})) == 2
    written = target.read_text()
    assert "the inbox" not in written and "AAAA" not in written and "BBBB" not in written and "tabId" not in written
    call, results = [json.loads(line)["message"]["content"] for line in written.splitlines()]
    assert call[0]["input"] == PRIVATE_TOOL_NOTE and results[0]["content"] == PRIVATE_TOOL_NOTE
    assert results[1]["content"] == [{"type": "text", "text": "a file"}, {"type": "text", "text": IMAGE_NOTE}]
    assert results[2] == {"type": "text", "text": IMAGE_NOTE}


def test_pasted_content_codes_encoded_addresses_and_other_projects_are_replaced():
    redactor = Redactor({}, own_projects=("-Users-anna-Desktop-masts",), listed=("Odense", "my Odense flat"))
    text = (
        'see <pasted_content id="0c61">an inbox\nwith two lines</pasted_content id="0c61"> and '
        "One-time code (B85B-32BD) copied; login?email=anna%40example.net&x=1; block 0000-7000; "
        "ls -Users-anna-Desktop-masts -Users-anna-Desktop-tax-2026; at my Odense flat"
    )
    cleaned = redactor.text(text)
    assert cleaned.endswith(f"at {LISTED_NOTE}")
    assert "an inbox" not in cleaned and PASTED_NOTE in cleaned
    assert "B85B-32BD" not in cleaned and "0000-7000" in cleaned
    assert "anna%40example.net" not in cleaned
    assert "-Users-anna-Desktop-masts" in cleaned and "tax-2026" not in cleaned and OTHER_PROJECT_NOTE in cleaned
    assert redactor.counts["pasted block"] == 1 and redactor.counts["other project's folder"] == 1


def test_a_dropped_message_keeps_its_place_and_loses_its_content():
    record = {
        "type": "assistant",
        "uuid": "u9",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "what the inbox said"}]},
    }
    kept = kept_record(record, {}, frozenset({"u9"}))
    assert kept == {"type": "assistant", "uuid": "u9", "message": {"role": "assistant", "content": DROPPED_NOTE}}


def test_the_project_folder_of_a_session_is_read_from_its_path(tmp_path):
    session = tmp_path / "-Users-anna-Desktop-masts" / "subagents" / "agent-1.jsonl"
    session.parent.mkdir(parents=True)
    session.touch()
    assert project_folder(session) == "-Users-anna-Desktop-masts"


def test_the_output_of_a_review_command_is_removed_and_its_input_kept():
    removed: dict[str, str] = {}
    review = re.compile("traj-")
    call = {"type": "tool_use", "id": "c1", "name": "Bash", "input": {"command": "grep inbox traj-draft/a.jsonl"}}
    other = {"type": "tool_use", "id": "c2", "name": "Bash", "input": {"command": "ls"}}
    assert kept_block(call, removed, review)["input"] == call["input"]
    kept_block(other, removed, review)
    private = kept_block(
        {"type": "tool_result", "tool_use_id": "c1", "content": "what the inbox said"}, removed, review
    )
    plain = kept_block({"type": "tool_result", "tool_use_id": "c2", "content": "a.txt"}, removed, review)
    assert private["content"] == REVIEW_NOTE and plain["content"] == "a.txt"
