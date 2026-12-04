import pytest

torch = pytest.importorskip("torch", reason="combining adapters needs torch")

from ranplan.combine_adapters import combine  # noqa: E402

A, B = "layer.q_proj.lora_A.weight", "layer.q_proj.lora_B.weight"


def stage(rank, alpha, seed, **settings):
    generator = torch.Generator().manual_seed(seed)
    config = {"peft_type": "LORA", "bias": "none", "r": rank, "lora_alpha": alpha, "target_modules": ["q_proj"],
              "base_model_name_or_path": f"base-{seed}", **settings}  # fmt: skip
    return config, {A: torch.randn(rank, 6, generator=generator), B: torch.randn(5, rank, generator=generator)}


def update(config, weights):
    return (config["lora_alpha"] / config["r"]) * weights[B] @ weights[A]


def test_the_combined_update_is_the_sum_of_the_stages_updates():
    stages = [stage(4, 8, seed=1), stage(4, 8, seed=2), stage(2, 6, seed=3)]
    config, weights = combine(stages)
    assert config["r"] == config["lora_alpha"] == 10 and config["base_model_name_or_path"] == "base-1"
    assert weights[A].shape == (10, 6) and weights[B].shape == (5, 10)
    assert torch.allclose(update(config, weights), sum(update(*s) for s in stages), atol=1e-5)


def test_adapters_whose_updates_do_not_add_up_are_refused():
    with pytest.raises(ValueError, match="use_dora"):
        combine([stage(4, 8, seed=1), stage(4, 8, seed=2, use_dora=True)])
    other = stage(4, 8, seed=2)
    other[1]["layer.v_proj.lora_A.weight"] = other[1].pop(A)
    with pytest.raises(ValueError, match="different weights"):
        combine([stage(4, 8, seed=1), other])
