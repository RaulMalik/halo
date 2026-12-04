"""Uploads the built writeup page to its Hugging Face Space, with `competition/cards/space.md` as the README.

    python competition/page/build.py && python competition/page/upload.py

It reads HF_TOKEN from the repository's .env, creates no Space and changes no Space's visibility.
"""

import logging
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from ranplan.modal_secrets import ENV_FILE, read_env_file

logger = logging.getLogger(__name__)

PAGE = Path(__file__).resolve().parent
SPACE = "zerocopyeng/mast-planning"
FILES = {
    "README.md": PAGE.parent / "cards" / "space.md",
    "index.html": PAGE / "index.html",
    "replay.html": PAGE / "replay.html",
    "replay-data.js": PAGE / "replay-data.js",
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    api = HfApi(token=read_env_file(ENV_FILE)["HF_TOKEN"])
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=path) for name, path in FILES.items()]
    api.create_commit(repo_id=SPACE, repo_type="space", operations=operations, commit_message="Update the writeup")
    private = api.repo_info(SPACE, repo_type="space").private
    logger.info("%s: %d files (%s)", SPACE, len(operations), "private" if private else "public")


if __name__ == "__main__":
    main()
