"""Uploads the cards in this folder to their Hugging Face repositories, each as the repository's README.md.

    python competition/cards/upload.py [card file name ...]

It reads HF_TOKEN from the repository's .env, creates no repository and changes no repository's visibility.
"""

import logging
import sys
from pathlib import Path

from huggingface_hub import HfApi

from ranplan.modal_secrets import ENV_FILE, read_env_file

logger = logging.getLogger(__name__)

CARDS = Path(__file__).resolve().parent
OWNER = "zerocopyeng"
# Card file, kind of repository, repository name.
REPOSITORIES = (
    ("model-adapter.md", "model", "gemma-4-26b-a4b-mast-planning"),
    ("model-merged.md", "model", "gemma-4-26b-a4b-mast-planning-merged"),
    ("model-stages.md", "model", "gemma-4-26b-a4b-mast-planning-stages"),
    ("model-sft-merged.md", "model", "gemma-4-26b-a4b-mast-planning-sft"),
    ("dataset-scenarios.md", "dataset", "mast-planning-scenarios"),
    ("dataset-teacher-episodes.md", "dataset", "mast-planning-teacher-episodes"),
    ("dataset-raypaths.md", "dataset", "ballerup-campus-raypaths"),
    ("dataset-trajectories.md", "dataset", "mast-planning-trajectories"),
)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    wanted = set(sys.argv[1:])
    unknown = wanted - {card for card, _, _ in REPOSITORIES}
    if unknown:
        raise SystemExit(f"no such card: {', '.join(sorted(unknown))}")
    api = HfApi(token=read_env_file(ENV_FILE)["HF_TOKEN"])
    for card, kind, name in REPOSITORIES:
        if wanted and card not in wanted:
            continue
        repository = f"{OWNER}/{name}"
        api.upload_file(
            path_or_fileobj=CARDS / card,
            path_in_repo="README.md",
            repo_id=repository,
            repo_type=kind,
            commit_message="Update the card",
        )
        private = api.repo_info(repository, repo_type=kind).private
        logger.info("%s -> %s (%s)", card, repository, "private" if private else "public")


if __name__ == "__main__":
    main()
