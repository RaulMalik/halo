import pytest

pytest.importorskip("pandas")

from ranplan.general_check import (  # noqa: E402
    GENERAL_TOOLS,
    answered_without_a_call,
    called,
    chosen_letter,
    instruction_items,
    is_json_with,
    last_number,
    tool_items,
)


def call(name, arguments):
    return {"content": None, "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def test_last_number_reads_the_final_figure_with_separators():
    assert last_number("First 3 apples, then 12.\nAnswer: 1,250.") == 1250.0
    assert last_number("Answer: -4.5") == -4.5
    assert last_number("no figures here") is None


def test_chosen_letter_takes_a_marked_answer_or_a_bare_letter():
    assert chosen_letter("B") == "B"
    assert chosen_letter("**C**") == "C"
    assert chosen_letter("D. Mitochondria") == "D"
    assert chosen_letter("A is wrong because of X. The answer is (C).") == "C"
    assert chosen_letter("Because of the options given, it depends.") is None


def test_called_needs_one_call_of_the_tool_with_the_expected_arguments():
    good = call("get_weather", '{"city": "copenhagen, Denmark"}')
    assert called(good, "get_weather", city="Copenhagen")
    assert not called(good, "search_web", query="Copenhagen")
    assert not called(call("get_weather", '{"city": "Oslo"}'), "get_weather", city="Copenhagen")
    assert not called(call("get_weather", "{not json"), "get_weather", city="Copenhagen")
    assert not called({"content": "It is sunny in Copenhagen."}, "get_weather", city="Copenhagen")
    two = {"tool_calls": good["tool_calls"] * 2}
    assert not called(two, "get_weather", city="Copenhagen")


def test_a_question_that_needs_no_tool_fails_when_a_tool_is_called():
    assert answered_without_a_call({"content": "It is Mars."}, "mars")
    assert not answered_without_a_call(call("search_web", '{"query": "red planet"}'), "mars")
    assert not answered_without_a_call({"content": "Venus."}, "mars")


def test_is_json_with_wants_exactly_the_keys_and_accepts_a_code_fence():
    assert is_json_with('```json\n{"city": "Tokyo", "country": "Japan"}\n```', {"city", "country"})
    assert not is_json_with('{"city": "Tokyo"}', {"city", "country"})
    assert not is_json_with("Tokyo, Japan", {"city", "country"})


def test_every_instruction_item_rejects_an_off_form_reply():
    for item in instruction_items():
        assert not item.passes({"content": "Sure! Here is a long reply that follows no requested form at all, eh."}), (
            item.prompt
        )


def test_every_tool_item_names_a_declared_tool_and_rejects_a_plain_refusal():
    names = {tool["function"]["name"] for tool in GENERAL_TOOLS}
    assert len(names) == len(GENERAL_TOOLS)
    for item in tool_items():
        assert item.tools == GENERAL_TOOLS
        assert not item.passes({"content": "I cannot help with that."}), item.prompt
