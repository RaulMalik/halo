"""Async GRPO on mast planning: Halo's environmental trainer with the `mast_planning` environment registered.

torchrun --nproc_per_node=<trainer GPUs> ranplan/train.py ranplan/configs/<recipe>.yaml

Run from the repository root with the root on PYTHONPATH (the Halo image sets it), so the Ray actors can
import `ranplan` when they rebuild the environment.
"""

import ranplan.halo_env  # noqa: F401  registers mast_planning before the trainer resolves environment_type
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
