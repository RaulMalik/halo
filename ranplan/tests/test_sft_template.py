import json
from pathlib import Path

import pytest

from ranplan.sft_template import render_as_thinking_off_rollout

transformers = pytest.importorskip("transformers")

REPO_ROOT = Path(__file__).resolve().parents[2]
ROLLOUT_TEMPLATE = (REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja").read_text()
GEMMA4 = "google/gemma-4-26B-A4B-it"
STOP = "<|tool_response>"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": "d",
            "parameters": {"type": "object", "properties": {"masts": {"type": "array"}}, "required": ["masts"]},
        },
    }
    for name in ("simulate", "submit")
]


def call(index: int, name: str, azimuth: int) -> dict:
    arguments = {"masts": [{"azimuth": azimuth, "downtilt": 5, "power": 46, "site": "S1"}]}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": arguments}}],
    }


def report(index: int) -> dict:
    return {"role": "tool", "tool_call_id": f"c{index}", "name": "simulate", "content": f"Run {index} of 6. Score 50."}


EPISODE = [
    {"role": "system", "content": "You plan masts."},
    {"role": "user", "content": "The brief."},
    call(1, "simulate", 10),
    report(1),
    call(2, "simulate", 20),
    report(2),
    call(3, "submit", 20),
]


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(GEMMA4, local_files_only=True)
    except OSError:
        pytest.skip(f"the {GEMMA4} tokenizer is not in the local cache")


def rollout_request(tokenizer, messages: list[dict]) -> str:
    """What the server renders before the planner's next call, with thinking off at the recipe's reasoning level."""
    return tokenizer.apply_chat_template(
        messages,
        tools=TOOLS,
        chat_template=ROLLOUT_TEMPLATE,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        reasoning_effort="low",
    )


def supervised_row(tokenizer, messages: list[dict]) -> str:
    derived = render_as_thinking_off_rollout(ROLLOUT_TEMPLATE)
    return tokenizer.apply_chat_template(
        messages, tools=TOOLS, chat_template=derived, tokenize=False, reasoning_effort="low"
    )


def test_the_first_call_row_is_the_first_request_plus_its_call(tokenizer):
    row = supervised_row(tokenizer, EPISODE[:3])
    request = rollout_request(tokenizer, EPISODE[:2])
    assert request.endswith("<|turn>model\n<|channel>thought\n<channel|>")
    assert row.startswith(request)
    completion = row[len(request) :]
    assert completion.startswith("<|tool_call>call:simulate{") and completion.endswith(STOP)
    assert completion.count(STOP) == 1


def test_every_later_request_is_a_prefix_of_the_whole_episode_row(tokenizer):
    row = supervised_row(tokenizer, EPISODE)
    assert "<|think|>" not in row and "<|channel>" not in row
    for turn in (4, 6):
        request = rollout_request(tokenizer, EPISODE[:turn])
        assert row.startswith(request), json.dumps(EPISODE[turn])
        assert row[len(request) :].startswith("<|tool_call>call:")
    assert row.endswith(STOP)


def test_a_template_without_the_rewritten_lines_is_refused():
    with pytest.raises(ValueError, match="expected one"):
        render_as_thinking_off_rollout("{{ messages }}")
