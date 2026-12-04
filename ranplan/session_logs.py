"""Turns Claude Code session files into the trajectories the submission attaches, with private content removed.

    python -m ranplan.session_logs --sessions ~/.claude/projects/<project>/*.jsonl --out ../trajectories

Only the conversation is kept: each user and assistant message with its text, reasoning, tool calls and tool
results. The harness's own records (request copies, account ids, file snapshots) are dropped. Browser tools
showed private pages, so their inputs and outputs are removed, and so is every image. Every value of the
repository's `.env`, every token-shaped string and every e-mail address is then replaced in what remains.
Run a secret scanner on the output before attaching it; this module is the first pass, not the proof.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .modal_secrets import ENV_FILE, read_env_file

logger = logging.getLogger(__name__)

KEPT_RECORDS = ("user", "assistant")
KEPT_FIELDS = ("type", "uuid", "parentUuid", "timestamp", "isSidechain", "isCompactSummary")
PRIVATE_TOOL_PREFIXES = ("mcp__claude-in-chrome__", "mcp__Claude_Browser__", "mcp__computer-use__")
PRIVATE_TOOL_NOTE = "[removed: a browser tool, which showed private pages]"
IMAGE_NOTE = "[image removed]"
# A value shorter than this is too likely to be an ordinary word to replace everywhere.
SHORTEST_SECRET = 8
KEPT_ADDRESSES = ("noreply@anthropic.com",)
KEPT_ADDRESS_DOMAINS = ("example.com", "example.org")
TOKEN_PATTERNS = {
    "Hugging Face token": r"hf_[A-Za-z0-9]{30,}",
    "API key": r"sk-[A-Za-z0-9_\-]{20,}",
    "Modal token": r"\ba[ks]-[A-Za-z0-9]{16,}",
    "White Circle key": r"\bwc[_-][A-Za-z0-9_\-]{20,}",
    "GitHub token": r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}",
    "JWT": r"eyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{20,}(?:\.[A-Za-z0-9_\-]+)?",
    "long base64": r"[A-Za-z0-9+/]{400,}={0,2}",
}
QUERY_SECRET = re.compile(r"([?&](?:token|code|key|claim|secret|signature|sig)=)[^&\s\"'<>)\]]{8,}", re.IGNORECASE)
ADDRESS = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+\-]*@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
# What follows the @ in Python source is a decorator, and its last name is no top-level domain.
ADDRESS_ENDINGS = ("com", "ai", "org", "net", "io", "dk", "dev", "edu", "co", "uk", "de", "app", "me")


class Redactor:
    """Replaces secrets in text and counts what it replaced, by kind."""

    def __init__(self, secrets: dict[str, str]) -> None:
        self.secrets = {name: value for name, value in secrets.items() if len(value) >= SHORTEST_SECRET}
        self.counts: Counter[str] = Counter()

    def text(self, text: str) -> str:
        for name, value in self.secrets.items():
            if value in text:
                self.counts[f".env {name}"] += text.count(value)
                text = text.replace(value, f"[REDACTED {name}]")
        for kind, pattern in TOKEN_PATTERNS.items():
            text, found = re.subn(pattern, f"[REDACTED {kind}]", text)
            self.counts[kind] += found
        text, found = QUERY_SECRET.subn(r"\1[REDACTED]", text)
        self.counts["secret in an address's query"] += found
        return ADDRESS.sub(self._address, text)

    def _address(self, match: re.Match[str]) -> str:
        address = match.group(0)
        domain = address.rsplit("@", 1)[1].lower()
        if address.lower() in KEPT_ADDRESSES or domain in KEPT_ADDRESS_DOMAINS:
            return address
        if domain.rsplit(".", 1)[1] not in ADDRESS_ENDINGS:
            return address
        self.counts["e-mail address"] += 1
        return "[e-mail address removed]"

    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            return {key: self.value(item) for key, item in value.items()}
        return value


def is_private_tool(name: str) -> bool:
    return name.startswith(PRIVATE_TOOL_PREFIXES)


def result_text(content: Any) -> Any:
    """A tool result's text; an image in it becomes a note."""
    if not isinstance(content, list):
        return content
    return [part if part.get("type") == "text" else {"type": "text", "text": IMAGE_NOTE} for part in content]


def kept_block(block: Any, private_calls: set[str]) -> Any:
    """One content block with only the fields a reader of the conversation needs. `private_calls` collects
    the ids of browser-tool calls, whose results are removed when they come."""
    if not isinstance(block, dict):
        return block
    kind = block.get("type")
    if kind == "text":
        return {"type": "text", "text": block.get("text", "")}
    if kind == "thinking":
        return {"type": "thinking", "thinking": block.get("thinking", "")}
    if kind == "tool_use":
        private = is_private_tool(block.get("name", ""))
        if private:
            private_calls.add(block.get("id"))
        return {
            "type": "tool_use",
            "id": block.get("id"),
            "name": block.get("name"),
            "input": PRIVATE_TOOL_NOTE if private else block.get("input"),
        }
    if kind == "tool_result":
        private = block.get("tool_use_id") in private_calls
        return {
            "type": "tool_result",
            "tool_use_id": block.get("tool_use_id"),
            "content": PRIVATE_TOOL_NOTE if private else result_text(block.get("content")),
        }
    if kind == "image":
        return {"type": "text", "text": IMAGE_NOTE}
    return {"type": kind}


def kept_record(record: dict[str, Any], private_calls: set[str]) -> dict[str, Any] | None:
    """The conversation part of one session record, or None for a record of the harness."""
    message = record.get("message")
    if record.get("type") not in KEPT_RECORDS or not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, list):
        content = [kept_block(block, private_calls) for block in content]
    kept = {field: record[field] for field in KEPT_FIELDS if field in record}
    kept["message"] = {"role": message.get("role"), "content": content}
    if message.get("model"):
        kept["message"]["model"] = message["model"]
    return kept


def export_session(source: Path, target: Path, redactor: Redactor) -> int:
    """Writes the kept, redacted records of one session file and returns how many there are."""
    private_calls: set[str] = set()
    written = 0
    with source.open() as lines, target.open("w") as out:
        for line in lines:
            kept = kept_record(json.loads(line), private_calls)
            if kept is not None:
                out.write(json.dumps(redactor.value(kept), ensure_ascii=False) + "\n")
                written += 1
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", nargs="+", required=True, type=Path, help="Claude Code session files.")
    parser.add_argument("--out", required=True, type=Path, help="Folder for the trajectories.")
    parser.add_argument("--also", nargs="*", default=[], help="More strings to remove, such as a pasted code.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    secrets = read_env_file(ENV_FILE) if ENV_FILE.is_file() else {}
    secrets.update({f"listed string {number}": text for number, text in enumerate(args.also, start=1)})
    redactor = Redactor(secrets)
    args.out.mkdir(parents=True, exist_ok=True)
    for source in args.sessions:
        written = export_session(source, args.out / source.name, redactor)
        logger.info("%s: %d messages kept", source.name, written)
    for kind, count in sorted(redactor.counts.items()):
        if count:
            logger.info("replaced %d x %s", count, kind)


if __name__ == "__main__":
    main()
