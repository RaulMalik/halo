"""Folds LoRA adapters trained one after another, each on the merged result of the ones before, into one
adapter for the original base model.

    python -m ranplan.combine_adapters --adapters <stage 1> <stage 2> <stage 3> --out <folder>

Merging an adapter adds `scale * B @ A` to a weight, so the stages' updates add up, and their sum is itself a
LoRA update: the A matrices stacked, and the B matrices, each times its scale, side by side. The combined
adapter has the sum of the ranks and a scale of 1. It differs from the chain of merges only by the rounding
each merge did when it saved the model, so score the combined adapter itself before reporting it.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

logger = logging.getLogger(__name__)

WEIGHTS_FILE = "adapter_model.safetensors"
CONFIG_FILE = "adapter_config.json"
A_MARK, B_MARK = ".lora_A.", ".lora_B."
# What has to match for the stages' updates to add up as plain LoRA on the same weights.
SHARED_SETTINGS = ("peft_type", "bias", "use_rslora", "use_dora", "modules_to_save", "rank_pattern", "alpha_pattern")
# The files a served adapter carries beside its weights; the last stage's are the ones the model was scored with.
SIDE_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "processor_config.json")


def read_adapter(folder: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    return json.loads((folder / CONFIG_FILE).read_text()), load_file(folder / WEIGHTS_FILE)


def combine(stages: list[tuple[dict, dict[str, torch.Tensor]]]) -> tuple[dict, dict[str, torch.Tensor]]:
    """The config and weights of one adapter equal to the stages applied in order. The config is the first
    stage's, so its base model and revision are the original ones. Raises when the stages are not plain LoRA
    over the same weights."""
    first_config, first_weights = stages[0]
    for config, weights in stages[1:]:
        differing = [key for key in SHARED_SETTINGS if config.get(key) != first_config.get(key)]
        if differing or sorted(config["target_modules"]) != sorted(first_config["target_modules"]):
            raise ValueError(f"the adapters differ in {differing or 'target_modules'}; their updates do not add up")
        if weights.keys() != first_weights.keys():
            raise ValueError("the adapters train different weights; their updates do not add up")
    if first_config.get("use_rslora") or first_config.get("use_dora") or first_config.get("bias") != "none":
        raise ValueError("only plain LoRA without bias can be combined this way")
    combined = {}
    for key in first_weights:
        if A_MARK in key:
            combined[key] = torch.cat([weights[key] for _, weights in stages], dim=0)
        elif B_MARK in key:
            scaled = [weights[key] * (config["lora_alpha"] / config["r"]) for config, weights in stages]
            combined[key] = torch.cat(scaled, dim=1)
        else:
            raise ValueError(f"{key} is neither a LoRA A nor a LoRA B matrix")
    rank = sum(config["r"] for config, _ in stages)
    return {**first_config, "r": rank, "lora_alpha": rank, "lora_dropout": 0.0, "inference_mode": True}, combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapters", nargs="+", required=True, type=Path, help="Adapter folders, first stage first.")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    config, weights = combine([read_adapter(folder) for folder in args.adapters])
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(weights, args.out / WEIGHTS_FILE, metadata={"format": "pt"})
    (args.out / CONFIG_FILE).write_text(json.dumps(config, indent=2))
    for name in SIDE_FILES:
        if (args.adapters[-1] / name).is_file():
            shutil.copy(args.adapters[-1] / name, args.out / name)
    logger.info(
        "wrote %s: rank %d on %s at %s",
        args.out,
        config["r"],
        config["base_model_name_or_path"],
        config.get("revision"),
    )


if __name__ == "__main__":
    main()
