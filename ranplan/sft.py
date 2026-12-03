"""Supervised training on teacher episodes (`ranplan/expert.py`): Halo's SFT, rendering each row the way the rollout
server renders a request with thinking off.

python ranplan/sft.py ranplan/configs/<recipe>.yaml

The recipe names the rollout's chat template under `chat_template`. This entry derives the supervised one from it
(`ranplan/sft_template.py`), writes it beside the run's outputs and trains under that file.
"""

import sys
import tempfile
from pathlib import Path

import yaml

from halo.entrypoints.script import with_distributed_teardown
from ranplan.sft_template import render_as_thinking_off_rollout
from scripts.training.sft import main


def derived_template_flags(recipe: Path) -> list[str]:
    """Flags that put the derived template in place of the recipe's. Raises when the recipe names no template."""
    rollout_template = yaml.safe_load(recipe.read_text()).get("chat_template")
    if not rollout_template:
        raise SystemExit(f"{recipe} names no chat_template: set it to the template the rollout server renders")
    derived = render_as_thinking_off_rollout(Path(rollout_template).read_text())
    with tempfile.NamedTemporaryFile("w", suffix=".jinja", prefix="thinking-off-", delete=False) as handle:
        handle.write(derived)
    return [f"--chat_template={handle.name}", "--force_chat_template=true"]


if __name__ == "__main__":
    sys.argv[2:2] = derived_template_flags(Path(sys.argv[1]))
    with_distributed_teardown(main)()
