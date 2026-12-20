"""Unit & parity tests for NETRA propagation, optimization, uncertainty & C++17 kernel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from netra.atmosphere import (
    AtmosphereState,
    itu_p838_rain_attenuation_db_per_km,
    koschmieder_extinction_per_km,
    solar_glare_multiplier,
)
from netra.benchmark import _call_cpp_eoir, _call_cpp_radar, _import_netra_cpp
from netra.dem import TerrainTile, load_aoi_tile
from netra.optimizer import (
    build_candidate_pool,
    optimize_highest_peak,
    optimize_netra,
    optimize_random_baseline,
)
from netra.propagation import (
    EOIRParams,
    RadarParams,
    SensorSite,
    evaluate_eoir_site,
    evaluate_radar_site,
)
from netra.uncertainty import run_monte_carlo_uncertainty

NETRA_ROOT = Path(__file__).resolve().parent.parent


def _make_flat_tile(n: int = 81, res_m: float = 350.0, elev: float = 1000.0) -> TerrainTile:
    pm = np.ones((n, n), dtype=bool)
    return TerrainTile(
        aoi_name="flat_test",
        label="Flat Test",
        regime="high_altitude_ridge",
        elevation_m=np.full((n, n), elev, dtype=np.float32),
        clutter_db=np.full((n, n), 0.5, dtype=np.float32),
        landcover_code=np.full((n, n), 60, dtype=np.uint8),
        priority_mask=pm,
        resolution_m=res_m,
        source="synthetic_flat",
        lat_center=34.0,
        lon_center=77.0,
    )


def _clear_atm() -> AtmosphereState:
    return AtmosphereState(
        name="clear",
        label="Clear",
        rain_rate_mm_hr=0.5,
        visibility_km=25.0,
        cloud_fog_prob=0.05,
        humidity_pct=35.0,
    )


def test_atmosphere_physics() -> None:
    g0 = itu_p838_rain_attenuation_db_per_km(9.4, 0.0)
    g5 = itu_p838_rain_attenuation_db_per_km(9.4, 5.0)
    g25 = itu_p838_rain_attenuation_db_per_km(9.4, 25.0)
    assert g0 == 0.0
    assert 0.0 < g5 < g25

    b_clear = koschmieder_extinction_per_km(25.0)
    b_fog = koschmieder_extinction_per_km(3.5)
    assert b_fog > b_clear

    bearings = np.array([135.0, 315.0], dtype=np.float32)
    mult = solar_glare_multiplier(bearings, solar_azimuth_deg=135.0, solar_elevation_deg=28.0)
    assert mult[0] < 0.75
    assert mult[1] == pytest.approx(1.0)


def test_radar_occlusion_and_range() -> None:
    tile = _make_flat_tile(n=101, res_m=350.0)
    # Place tall ridge wall east of center
    tile.elevation_m[:, 58] = 1700.0
    site = SensorSite(row=50, col=50, kind="radar")
    pd = evaluate_radar_site(tile, site, _clear_atm(), RadarParams())

    assert pd[50, 50] == pytest.approx(0.995, abs=1e-3)
    assert pd[50, 68] == 0.0  # behind wall -> blind zone
    assert pd[0, 0] == 0.0    # outside 24 km max range


def test_eoir_monsoon_degradation() -> None:
    tile = _make_flat_tile(n=81, res_m=250.0)
    site = SensorSite(row=40, col=40, kind="eoir")
    clear = _clear_atm()
    monsoon = AtmosphereState("monsoon", "Monsoon", 22.0, 3.5, 0.70, 92.0)

    pd_c = evaluate_eoir_site(tile, site, clear, EOIRParams())
    pd_m = evaluate_eoir_site(tile, site, monsoon, EOIRParams())
    assert float(np.mean(pd_m)) < 0.60 * float(np.mean(pd_c))


def test_optimizer_beats_baselines() -> None:
    aoi_cfg = {"label": "Ladakh", "regime": "high_altitude_ridge", "base_elevation_m": 3600.0, "relief_m": 1850.0}
    tile = load_aoi_tile("ladakh_ridge", aoi_cfg, size_m=30000.0, resolution_m=300.0, seed=42, try_real_dem=False)
    atm = AtmosphereState("winter", "Winter", 4.0, 9.5, 0.30, 62.0)
    pool = build_candidate_pool(tile, atm, RadarParams(), EOIRParams(), stride=10, edge_margin_cells=6)

    _r_res, r_stats = optimize_random_baseline(pool, tile.priority_mask, 2, 2, n_seeds=10, seed=42)
    p_res = optimize_highest_peak(pool, tile.priority_mask, 2, 2)
    n_res = optimize_netra(
        pool,
        tile.priority_mask,
        2,
        2,
        {"min_site_separation_m": 1800.0, "sa_iterations": 60, "sa_temp_init": 0.015, "sa_temp_decay": 0.97, "use_local_swap": True},
        seed=42,
    )

    assert n_res.evaluation.coverage_frac >= p_res.evaluation.coverage_frac
    assert n_res.evaluation.coverage_frac >= r_stats["coverage_mean"]
    assert 0.0 <= n_res.evaluation.redundancy_frac <= 1.0


def test_uncertainty_envelope() -> None:
    aoi_cfg = {"label": "Ladakh", "regime": "high_altitude_ridge", "base_elevation_m": 3600.0, "relief_m": 1850.0}
    tile = load_aoi_tile("ladakh_ridge", aoi_cfg, size_m=30000.0, resolution_m=300.0, seed=42, try_real_dem=False)
    sites = [SensorSite(40, 40, "radar"), SensorSite(60, 60, "eoir")]
    mc = run_monte_carlo_uncertainty(tile, sites, _clear_atm(), RadarParams(), EOIRParams(), n_samples=8, seed=7)
    assert mc.coverage_p10 <= mc.coverage_p50 <= mc.coverage_p90


def test_cpp_python_parity() -> None:
    mod = _import_netra_cpp(NETRA_ROOT / "cpp" / "build")
    if mod is None:
        pytest.skip("netra_cpp extension not built")

    aoi_cfg = {"label": "Ladakh", "regime": "high_altitude_ridge", "base_elevation_m": 3600.0, "relief_m": 1850.0}
    tile = load_aoi_tile("ladakh_ridge", aoi_cfg, size_m=30000.0, resolution_m=300.0, seed=42, try_real_dem=False)
    atm = AtmosphereState("winter", "Winter", 4.0, 9.5, 0.30, 62.0)
    sr, sc = tile.shape[0] // 2, tile.shape[1] // 2

    py_rad = evaluate_radar_site(tile, SensorSite(sr, sc, "radar"), atm, RadarParams())
    cpp_rad = _call_cpp_radar(mod, tile, SensorSite(sr, sc, "radar"), atm, RadarParams())
    assert float(np.max(np.abs(py_rad - cpp_rad))) <= 1e-4

    py_eo = evaluate_eoir_site(tile, SensorSite(sr, sc, "eoir"), atm, EOIRParams())
    cpp_eo = _call_cpp_eoir(mod, tile, SensorSite(sr, sc, "eoir"), atm, EOIRParams())
    assert float(np.max(np.abs(py_eo - cpp_eo))) <= 1e-4
