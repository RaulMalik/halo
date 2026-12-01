import numpy as np

from ranplan.campus import Mast, data_root
from ranplan.physics import Deployment, NetworkEvaluator, PathDatabase


def test_evaluate_matches_the_validated_link_budget(campus):
    reference = NetworkEvaluator(PathDatabase.from_parquet(data_root() / "ballerup-free"))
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
