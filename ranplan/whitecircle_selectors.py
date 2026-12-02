"""Makes this task's White Circle policies read tool calls.

    halo run create-whitecircle-policies --environment-id <id> --policies ranplan/whitecircle/policies.json
    python -m ranplan.whitecircle_selectors --policies ranplan/whitecircle/policies.json

Halo's tool creates policies that select an assistant's messages. This planner answers in tool calls and
writes no text, so such a policy is selected for none of its events. Run after Halo's tool, this sets every
policy the file names to select a tool call's arguments as well, for any role and direction: a tool event
carries no role, and one limited to the assistant's output is still passed over.
"""

import argparse
import json
import logging
import os
from pathlib import Path

import whitecircle
from whitecircle.types.policies import EventSelector

logger = logging.getLogger(__name__)

SELECTORS = (("message", "content"), ("tool", "arguments"))


def policy_names(path: Path) -> list[str]:
    return [policy["name"] for policies in json.loads(path.read_text()).values() for policy in policies]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policies", required=True, type=Path, help="The policy file given to Halo's tool.")
    parser.add_argument("--region", default="us")
    args = parser.parse_args()

    client = whitecircle.WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], region=args.region)
    stored = {policy.name: policy.id for policy in client.policies.list()}
    names = policy_names(args.policies)
    missing = [name for name in names if name not in stored]
    if missing:
        raise SystemExit(f"Not in White Circle yet, create them with Halo's tool first: {', '.join(missing)}")
    for name in names:
        client.policies.update(
            stored[name],
            event_selector_list=[EventSelector(type=kind, field=field) for kind, field in SELECTORS],
            role_list=[],
            applies_to="any",
        )
        logger.info("%s (%s) now reads tool-call arguments", name, stored[name])


if __name__ == "__main__":
    main()
