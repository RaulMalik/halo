import pytest

# Halo's eval entry point imports Triton, which only the image holds.
pytest.importorskip("triton")

from ranplan.evaluate import episode_seed  # noqa: E402


def test_runs_with_different_seeds_share_no_sampling_seed():
    episodes = 3
    blocks = [{episode_seed(seed, episodes, sample) for sample in range(episodes)} for seed in range(5)]
    assert all(len(block) == episodes for block in blocks)
    assert len(set().union(*blocks)) == 5 * episodes


def test_seed_zero_samples_episode_k_with_seed_k():
    assert [episode_seed(0, 3, sample) for sample in range(3)] == [0, 1, 2]
