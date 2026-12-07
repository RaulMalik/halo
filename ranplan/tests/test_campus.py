import numpy as np
import pytest

from ranplan import campus as campus_module
from ranplan.campus import Mast, campus_folder, load_campus
from ranplan.physics import Deployment, NetworkEvaluator, PathDatabase


def test_evaluate_matches_the_validated_link_budget(campus):
    reference = NetworkEvaluator(PathDatabase.from_parquet(campus_folder()))
    rng = np.random.default_rng(0)
    for _ in range(10):
        sites = rng.choice(campus.n_sites, size=int(rng.integers(1, 12)), replace=False)
        masts = [
            Mast(int(s), float(rng.uniform(-180, 180)), float(rng.uniform(-5, 25)), float(rng.uniform(30, 46)))
            for s in sites
        ]
        active = np.zeros(campus.n_sites, bool)
        azimuth, downtilt, power = np.zeros(campus.n_sites), np.zeros(campus.n_sites), np.full(campus.n_sites, 40.0)
        for mast in masts:
            active[mast.site] = True
            azimuth[mast.site], downtilt[mast.site], power[mast.site] = (
                mast.azimuth_deg,
                mast.downtilt_deg,
                mast.power_dbm,
            )

        expected = reference.evaluate(Deployment(active, azimuth, downtilt, power))
        got = campus.evaluate(masts)

        reached = np.isfinite(expected.rsrp_dbm)
        assert np.array_equal(np.isfinite(got.rsrp_dbm), reached)
        assert np.allclose(got.rsrp_dbm[reached], expected.rsrp_dbm[reached], atol=1e-9)
        assert np.allclose(got.rate_mbps, expected.spectral_efficiency * 100.0, atol=1e-9)
        assert np.array_equal(np.array(sites)[got.serving[got.covered]], expected.serving_site[got.covered])


def test_no_masts_serve_nobody(campus):
    link = campus.evaluate([])
    assert not link.covered.any()
    assert link.rate_mbps.sum() == 0


def test_zones_partition_the_measurement_grid(campus):
    points = np.concatenate([zone.points for zone in campus.zones])
    assert sorted(points.tolist()) == list(range(campus.n_points))
    for zone in campus.zones:
        assert campus.indoor[zone.points].all() == zone.indoor
        assert campus.indoor[zone.points].any() == zone.indoor


def test_ray_paths_are_fetched_when_not_on_disk(monkeypatch, tmp_path):
    """Off my machine there is no local data folder: the loader falls back to the Hugging Face dataset."""
    asked = {}
    local = campus_folder().parent

    def fetch(repo_id, repo_type, allow_patterns):
        asked.update(repo_id=repo_id, repo_type=repo_type, allow_patterns=allow_patterns)
        return str(local)

    monkeypatch.setattr(campus_module, "data_root", lambda: tmp_path)
    monkeypatch.setattr(campus_module, "snapshot_download", fetch)
    load_campus.cache_clear()
    try:
        fetched = load_campus()
    finally:
        load_campus.cache_clear()
    assert asked == {
        "repo_id": campus_module.RAY_PATH_REPO,
        "repo_type": "dataset",
        "allow_patterns": "ballerup-free/*",
    }
    assert fetched.n_sites == 99


def test_a_campus_found_nowhere_is_named_in_the_error(monkeypatch, tmp_path):
    monkeypatch.setattr(campus_module, "data_root", lambda: tmp_path)
    monkeypatch.setattr(campus_module, "snapshot_download", lambda *args, **kwargs: str(tmp_path))
    load_campus.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="no ray-path dataset for campus 'atlantis'"):
            load_campus("atlantis")
    finally:
        load_campus.cache_clear()
