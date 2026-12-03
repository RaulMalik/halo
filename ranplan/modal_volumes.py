"""The Modal Volumes more than one app mounts, and where a container sees each."""

from pathlib import PurePosixPath

WEIGHTS_VOLUME = "ranplan-hf-cache"
# Halo's images keep files in their own Hugging Face cache folder, and Modal mounts a Volume only on an empty path.
WEIGHTS_IN_CONTAINER = "/mnt/hf"

CHECKPOINTS_VOLUME = "ranplan-checkpoints"
CHECKPOINTS_IN_CONTAINER = "/mnt/checkpoints"
ADAPTERS_FOLDER = "adapters"
MERGED_FOLDER = "merged"


def merged_checkpoint_path(name: str) -> str:
    """Where a container sees the merged checkpoint `name`."""
    return str(PurePosixPath(CHECKPOINTS_IN_CONTAINER) / MERGED_FOLDER / name)
