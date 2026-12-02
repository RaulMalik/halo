"""Hands keys from the repository's .env to a Modal container. The file is read on the machine that deploys;
inside a container the keys arrive as environment variables and nothing is read."""

import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = REPO_ROOT / ".env"


def read_env_file(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name and not name.startswith("#"):
            values[name.strip()] = value.strip().strip("\"'")
    return values


def named_keys(names: tuple[str, ...], required: tuple[str, ...] = (), env_file: Path = ENV_FILE) -> dict[str, str]:
    """The named keys, from the environment first and the file second. A `required` key left empty stops the run."""
    values = read_env_file(env_file) if env_file.is_file() else {}
    keys = {name: os.environ.get(name) or values.get(name, "") for name in names}
    missing = [name for name in required if not keys[name]]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in {env_file}.")
    return keys


def secret_from_env_file(names: tuple[str, ...], required: tuple[str, ...] = ()) -> modal.Secret:
    return modal.Secret.from_dict(named_keys(names, required) if modal.is_local() else {})
