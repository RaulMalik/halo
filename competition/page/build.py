"""Builds the writeup page, `index.html`, from `competition/WRITEUP.md` and the result files under
`competition/artifacts/`. A line `<!-- figure: NAME -->` in the writeup becomes that figure; every other
HTML comment is left out.

    python competition/page/build.py
"""

import json
import logging
import re
from pathlib import Path

from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

PAGE = Path(__file__).resolve().parent
COMPETITION = PAGE.parent
ARTIFACTS = COMPETITION / "artifacts"
SPLIT = "heldout"
# The planners the first figure places at six simulator runs: label, where the score is read, and its group.
PLANNERS = (
    ("Base Gemma 4", "gemma4-26b-base-nothink-marked", "stage"),
    ("GRPO from base, 200 steps", "gemma4-main-v1-step200", "stage"),
    ("Supervised only", "gemma4-sft-v2", "stage"),
    ("Supervised, then 60 GRPO steps", "gemma4-mast-planning-r192", "ours"),
)
API_MODELS = {"openai/gpt-6.2-sol": "gpt-6.2-sol", "deepseek/deepseek-v4.1-flash-1017": "DeepSeek v4.1 flash"}
SEARCH_NAMES = {"random": "best of random plans", "genetic": "genetic algorithm", "greedy": "greedy search"}
# The arms of the restriction experiment: what checks the client's restrictions in the reward, and the run.
ARMS = (
    ("the scenario's own record", "gemma4-sft2-grpo-v1"),
    ("White Circle's verdict", "gemma4-sft2-grpo-whitecircle"),
    ("nothing", "gemma4-sft2-grpo-unchecked"),
)
ARM_BLOCK_STEPS = 6
VIOLATED = "outcome/restriction_violated"
FIGURES = {
    "runs": '<figure id="runs"></figure>',
    "arms": '<figure id="arms"></figure>',
    "replay": '<iframe id="replay" src="replay.html" title="Episodes replayed on the campus map" loading="lazy"></iframe>',
}
FIGURE_MARK = re.compile(r"<!-- figure: (\w+) -->")
OTHER_COMMENT = re.compile(r"<!--(?! figure: \w+ -->).*?-->\n?", re.DOTALL)


def results() -> dict:
    """What the first figure draws: each planner's held-out score at six runs, and each search method's by runs."""
    planners = []
    for label, folder, group in PLANNERS:
        summary = json.loads((ARTIFACTS / folder / "summary.json").read_text())[SPLIT]
        planners.append({"label": label, "group": group, "score": summary["score"], "episodes": summary["episodes"]})
    api = json.loads((ARTIFACTS / "api-baselines-heldout100.json").read_text())["models"]
    for model, label in API_MODELS.items():
        planners.append(
            {"label": label, "group": "api", "score": api[model]["score"], "episodes": api[model]["completed"]}
        )
    search: dict[str, list] = {}
    for method, row in json.loads((ARTIFACTS / f"baselines-{SPLIT}.json").read_text())["methods"].items():
        name, runs = method.split("@")
        search.setdefault(SEARCH_NAMES[name], []).append([int(runs), row["score"]])
    return {"planners": planners, "search": {name: sorted(points) for name, points in search.items()}}


def arms() -> dict:
    """Each arm's share of training episodes that broke a restriction, as the mean over blocks of steps."""
    lines = []
    for label, folder in ARMS:
        history = json.loads((ARTIFACTS / folder / "trainer_state.json").read_text())["log_history"]
        steps = [row[VIOLATED] for row in history if VIOLATED in row]
        blocks = [steps[start : start + ARM_BLOCK_STEPS] for start in range(0, len(steps), ARM_BLOCK_STEPS)]
        lines.append({"label": label, "rates": [sum(block) / len(block) for block in blocks]})
    return {"block_steps": ARM_BLOCK_STEPS, "arms": lines}


def body() -> tuple[str, str]:
    """The page's title and its content as HTML."""
    text = OTHER_COMMENT.sub("", (COMPETITION / "WRITEUP.md").read_text())
    title = re.search(r"^# (.+)$", text, re.MULTILINE).group(1)
    rendered = MarkdownIt("commonmark", {"html": True}).enable("table").render(text)
    missing = set(FIGURE_MARK.findall(rendered)) - set(FIGURES)
    if missing:
        raise SystemExit(f"the writeup names figures the page does not have: {', '.join(sorted(missing))}")
    return title, FIGURE_MARK.sub(lambda mark: FIGURES[mark.group(1)], rendered)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    title, content = body()
    page = (PAGE / "template.html").read_text()
    for mark, value in (
        ("{{title}}", title),
        ("{{content}}", content),
        ("{{results}}", json.dumps({**results(), "restriction": arms()})),
    ):
        if page.count(mark) != 1:
            raise SystemExit(f"template.html must hold {mark} once")
        page = page.replace(mark, value)
    (PAGE / "index.html").write_text(page)
    logger.info("wrote %s: %d bytes", PAGE / "index.html", len(page))


if __name__ == "__main__":
    main()
