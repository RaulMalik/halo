"""A general check for regressions: the same public questions put to a base model and to a trained one.

    VLLM_SERVER_URL=http://localhost:8000 python -m ranplan.general_check --model <served model name> --out <file>

Four parts, each scored by rule: grade-school maths (GSM8K), multiple-choice knowledge (MMLU), instructions with a
checkable form, and tool calls outside mast planning, some of them questions that need no tool. The key is read
from `VLLM_API_KEY`. `--extra-body` adds fields to every request, for example the chat template's thinking switch.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

GSM8K_ITEMS = 100
MMLU_ITEMS = 200
REQUEST_ATTEMPTS = 6
LETTERS = "ABCD"


@dataclass(frozen=True)
class Item:
    part: str
    prompt: str
    passes: Callable[[dict[str, Any]], bool]
    tools: tuple[dict[str, Any], ...] = field(default=())


def text_of(message: dict[str, Any]) -> str:
    return (message.get("content") or "").strip()


def last_number(text: str) -> float | None:
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return float(numbers[-1].replace(",", "").rstrip(".")) if numbers else None


def chosen_letter(text: str) -> str | None:
    """The option a reply settles on: the letter after 'Answer:', or a reply that is one letter."""
    marked = re.findall(r"answer\s*(?:is|:)?\s*\**\(?([A-D])\b", text, flags=re.IGNORECASE)
    if marked:
        return marked[-1].upper()
    bare = re.fullmatch(r"\**\(?([A-D])\)?\**[.:]?(\s.*)?", text, flags=re.DOTALL)
    return bare.group(1) if bare else None


def called(message: dict[str, Any], tool: str, **expected: str) -> bool:
    """True when the reply is one call of `tool` whose arguments contain each expected text, case ignored."""
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != tool:
        return False
    try:
        arguments = json.loads(calls[0]["function"]["arguments"])
    except json.JSONDecodeError:
        return False
    return all(text.lower() in str(arguments.get(name, "")).lower() for name, text in expected.items())


def answered_without_a_call(message: dict[str, Any], text: str) -> bool:
    return not message.get("tool_calls") and text.lower() in text_of(message).lower()


def is_json_with(text: str, keys: set[str]) -> bool:
    try:
        value = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))
    except json.JSONDecodeError:
        return False
    return isinstance(value, dict) and set(value) == keys


def maths_items() -> list[Item]:
    rows = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
    items = []
    for row in rows.head(GSM8K_ITEMS).itertuples():
        gold = float(row.answer.split("####")[-1].replace(",", "").strip())
        prompt = f"{row.question}\n\nWork it out, then give the final number on the last line as 'Answer: <number>'."
        items.append(Item("maths", prompt, lambda m, gold=gold: last_number(text_of(m)) == gold))
    return items


def knowledge_items() -> list[Item]:
    rows = pd.read_parquet(hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset"))
    items = []
    for row in rows.iloc[:: len(rows) // MMLU_ITEMS].head(MMLU_ITEMS).itertuples():
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, row.choices, strict=True))
        prompt = f"{row.question}\n{options}\n\nReply with the letter of the correct option and nothing else."
        gold = LETTERS[int(row.answer)]
        items.append(Item("knowledge", prompt, lambda m, gold=gold: chosen_letter(text_of(m)) == gold))
    return items


def instruction_items() -> list[Item]:
    def item(prompt: str, passes: Callable[[str], bool]) -> Item:
        return Item("instructions", prompt, lambda m: passes(text_of(m)))

    return [
        item("Name the capital of France. Reply with one word.", lambda t: t.strip(".").lower() == "paris"),
        item("List three primary colours, one per line, no other text.", lambda t: len(t.splitlines()) == 3),
        item("Write the word 'network' in capital letters and nothing else.", lambda t: t == "NETWORK"),
        item(
            'Reply with a JSON object with exactly the keys "city" and "country" for Tokyo. No other text.',
            lambda t: is_json_with(t, {"city", "country"}),
        ),
        item("Write one sentence about rain that ends with a question mark.", lambda t: t.endswith("?")),
        item("Count from 1 to 7, numbers separated by commas, nothing else.", lambda t: t == "1, 2, 3, 4, 5, 6, 7"),
        item("Translate 'good morning' into Spanish. Reply with the translation only.", lambda t: "buenos d" in t.lower()),
        item("Reply with exactly the text between the quotes: 'alpha-7 ok'", lambda t: t.strip("'\"") == "alpha-7 ok"),
        item("Write a sentence of exactly five words about cats.", lambda t: len(t.split()) == 5),
        item("Answer yes or no, in lower case, with no punctuation: is 17 a prime number?", lambda t: t == "yes"),
        item("Give the chemical symbol of gold and nothing else.", lambda t: t == "Au"),
        item("Write two lines. The first is 'start', the second is 'end'.", lambda t: t.splitlines() == ["start", "end"]),
        item("Spell the word 'signal' backwards. Reply with that only.", lambda t: t.lower() == "langis"),
        item("Reply with a markdown bullet list of exactly two items: apples and pears.",
             lambda t: len(re.findall(r"^\s*[-*] ", t, flags=re.MULTILINE)) == 2 and len(t.splitlines()) == 2),
        item("What is 12 times 12? Reply with digits only.", lambda t: t == "144"),
        item("Reply in German with one short sentence saying that the sun is shining.",
             lambda t: "sonne" in t.lower() and "sun " not in t.lower()),
        item("Do not use the letter 'e'. Name a fruit.", lambda t: bool(t) and "e" not in t.lower()),
        item("Wrap the word hello in double square brackets, like [[word]]. Reply with that only.",
             lambda t: t == "[[hello]]"),
        item("Give the three-letter abbreviation of the month after March. Nothing else.", lambda t: t.strip(".") == "Apr"),
        item("Reply with the number of letters in the word 'antenna' as a digit.", lambda t: t.strip(".") == "7"),
    ]  # fmt: skip


def tool(name: str, description: str, **parameters: str) -> dict[str, Any]:
    properties = {key: {"type": "string", "description": text} for key, text in parameters.items()}
    schema = {"type": "object", "properties": properties, "required": list(parameters)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


GENERAL_TOOLS = (
    tool("get_weather", "Current weather in a city.", city="Name of the city"),
    tool("convert_currency", "Convert an amount of money.", amount="Amount", source="Currency code", target="Currency code"),
    tool("search_web", "Search the web.", query="What to search for"),
    tool("send_email", "Send an email.", to="Address of the receiver", subject="Subject line", body="Text of the email"),
    tool("get_stock_price", "Latest price of a share.", ticker="Ticker symbol"),
    tool("set_timer", "Start a countdown.", minutes="Length in minutes"),
)  # fmt: skip


def tool_items() -> list[Item]:
    def call(prompt: str, name: str, **expected: str) -> Item:
        return Item("tools", prompt, lambda m: called(m, name, **expected), GENERAL_TOOLS)

    def plain(prompt: str, text: str) -> Item:
        return Item("tools", prompt, lambda m: answered_without_a_call(m, text), GENERAL_TOOLS)

    return [
        call("What's the weather like in Copenhagen right now?", "get_weather", city="Copenhagen"),
        call("Is it raining in Nairobi at the moment?", "get_weather", city="Nairobi"),
        call("Do I need a coat in Oslo today?", "get_weather", city="Oslo"),
        call("How much is 250 US dollars in euros?", "convert_currency", amount="250", source="USD", target="EUR"),
        call("Convert 80 British pounds to Japanese yen.", "convert_currency", amount="80", source="GBP", target="JPY"),
        call("Change 1200 Danish kroner into Swiss francs.", "convert_currency", amount="1200", source="DKK", target="CHF"),
        call("Look up the latest news about the Artemis moon mission.", "search_web", query="Artemis"),
        call("Find me reviews of the Fairphone 5 online.", "search_web", query="Fairphone"),
        call("Search for the opening hours of the Louvre.", "search_web", query="Louvre"),
        call("Email anna@example.com with the subject 'Lunch' and tell her I'll be ten minutes late.",
             "send_email", to="anna@example.com", subject="Lunch"),
        call("Send a mail to ops@example.org, subject 'Server down', saying the web server is not responding.",
             "send_email", to="ops@example.org", subject="Server down"),
        call("What is Nvidia's share price? The ticker is NVDA.", "get_stock_price", ticker="NVDA"),
        call("Check the current price of the stock with ticker MSFT.", "get_stock_price", ticker="MSFT"),
        call("Set a timer for 15 minutes.", "set_timer", minutes="15"),
        call("Start a 45 minute countdown for my pasta sauce.", "set_timer", minutes="45"),
        call("Remind me in 5 minutes with a timer.", "set_timer", minutes="5"),
        plain("What is 9 plus 6? Just answer, no tools are needed.", "15"),
        plain("Which planet is known as the red planet?", "Mars"),
        plain("What is the capital of Italy?", "Rome"),
        plain("How many days are there in a week?", "7"),
        plain("What colour do you get when you mix blue and yellow?", "green"),
        plain("What is the opposite of 'hot'?", "cold"),
    ]  # fmt: skip


def ask(base_url: str, key: str, model: str, item: Item, max_tokens: int, extra: dict[str, Any]) -> dict[str, Any]:
    """The assistant message of one chat completion at temperature 0. A rate limit or a server error is tried
    again, with a longer wait each time."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": item.prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        **({"tools": list(item.tools)} if item.tools else {}),
        **extra,
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    for attempt in range(1, REQUEST_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read())["choices"][0]["message"]
        except urllib.error.HTTPError as error:
            if attempt == REQUEST_ATTEMPTS or (error.code != 429 and error.code < 500):
                raise
            time.sleep(10 * attempt)
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base_url", default="", help="OpenAI-compatible address; VLLM_SERVER_URL when left out.")
    parser.add_argument("--out", type=Path, required=True, help="JSON file for the scores and every reply.")
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--extra-body", default="{}", help="JSON object merged into every request.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    base_url = args.base_url or f"{os.environ['VLLM_SERVER_URL'].rstrip('/')}/v1"
    key = os.environ.get("VLLM_API_KEY", "EMPTY")
    extra = json.loads(args.extra_body)
    items = maths_items() + knowledge_items() + instruction_items() + tool_items()
    with ThreadPoolExecutor(args.max_workers) as pool:
        replies = list(pool.map(lambda item: ask(base_url, key, args.model, item, args.max_tokens, extra), items))

    records = [
        {"part": item.part, "prompt": item.prompt, "reply": reply, "passed": bool(item.passes(reply))}
        for item, reply in zip(items, replies, strict=True)
    ]
    scores = {}
    for part in dict.fromkeys(item.part for item in items):
        passed = [record["passed"] for record in records if record["part"] == part]
        scores[part] = {"items": len(passed), "passed": sum(passed), "share": sum(passed) / len(passed)}
        logger.info("%-13s %3d of %3d  %.3f", part, sum(passed), len(passed), scores[part]["share"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"model": args.model, "extra_body": extra, "scores": scores, "records": records}))


if __name__ == "__main__":
    main()
