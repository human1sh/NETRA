"""Python vs C++17 latency and numerical parity benchmark."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .atmosphere import AtmosphereState
from .dem import TerrainTile
from .propagation import (
    EOIRParams,
    RadarParams,
    SensorSite,
    evaluate_eoir_site,
    evaluate_radar_site,
)


def _import_netra_cpp(cpp_build_dir: Path) -> Any | None:
    if not cpp_build_dir.exists():
        return None
    bdir = str(cpp_build_dir.resolve())
    if bdir not in sys.path:
        sys.path.insert(0, bdir)
    try:
        import netra_cpp  # type: ignore[import-not-found]

        return netra_cpp
    except ImportError:
        return None


def _call_cpp_radar(
    mod: Any,
    tile: TerrainTile,
    site: SensorSite,
    atm: AtmosphereState,
    params: RadarParams,
) -> np.ndarray:
    return np.asarray(
        mod.evaluate_radar_site(
            tile.elevation_m,
            tile.clutter_db,
            site.row,
            site.col,
            tile.resolution_m,
            params.mast_height_m,
            params.target_height_m,
            params.max_range_m,
            params.frequency_ghz,
            params.ref_range_m,
            params.snr_ref_db,
            params.snr_detect_50_db,
            params.snr_slope_db,
            params.min_grazing_deg,
            params.fresnel_clearance_frac,
            params.refraction_k,
            atm.rain_rate_mm_hr,
        ),
        dtype=np.float32,
    )


def _call_cpp_eoir(
    mod: Any,
    tile: TerrainTile,
    site: SensorSite,
    atm: AtmosphereState,
    params: EOIRParams,
) -> np.ndarray:
    return np.asarray(
        mod.evaluate_eoir_site(
            tile.elevation_m,
            site.row,
            site.col,
            tile.resolution_m,
            params.mast_height_m,
            params.target_height_m,
            params.max_range_m,
            params.contrast_threshold,
            params.lwir_extinction_scale,
            params.cloud_obscuration_weight,
            atm.visibility_km,
            atm.cloud_fog_prob,
            params.solar_azimuth_deg,
            params.solar_elevation_deg,
            params.glare_half_angle_deg,
            params.glare_penalty,
            params.p_detect_clear_max,
        ),
        dtype=np.float32,
    )


def run_benchmark(
    plan_tile: TerrainTile,
    full_tile: TerrainTile,
    atm: AtmosphereState,
    radar_params: RadarParams,
    eoir_params: EOIRParams,
    cpp_build_dir: Path,
    num_repeats: int = 5,
    coverage_threshold: float = 0.80,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run parity + single-core latency benchmark comparing Python vs C++17.

    Returns (metrics_dict, abs_diff_samples_for_plot).
    """
    mod = _import_netra_cpp(cpp_build_dir)
    if mod is None:
        return {"cpp_available": False}, np.zeros(0, dtype=np.float32)

    sr_p, sc_p = plan_tile.shape[0] // 2, plan_tile.shape[1] // 2
    site_p = SensorSite(row=sr_p, col=sc_p, kind="radar")
    site_e = SensorSite(row=sr_p, col=sc_p, kind="eoir")

    # --- 1. Numerical parity on planning tile ---
    py_rad = evaluate_radar_site(plan_tile, site_p, atm, radar_params)
    cpp_rad = _call_cpp_radar(mod, plan_tile, site_p, atm, radar_params)
    rad_diff = np.abs(py_rad - cpp_rad)
    rad_max_diff = float(np.max(rad_diff))
    rad_cov_diff = float(
        abs(np.mean(py_rad >= coverage_threshold) - np.mean(cpp_rad >= coverage_threshold))
    )

    py_eoir = evaluate_eoir_site(plan_tile, site_e, atm, eoir_params)
    cpp_eoir = _call_cpp_eoir(mod, plan_tile, site_e, atm, eoir_params)
    eoir_diff = np.abs(py_eoir - cpp_eoir)
    eoir_max_diff = float(np.max(eoir_diff))
    eoir_cov_diff = float(
        abs(np.mean(py_eoir >= coverage_threshold) - np.mean(cpp_eoir >= coverage_threshold))
    )

    # --- 2. Planning grid latency (200 x 200 @ 150 m) ---
    py_plan_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = evaluate_radar_site(plan_tile, site_p, atm, radar_params)
        py_plan_times.append((time.perf_counter() - t0) * 1000.0)

    cpp_plan_times = []
    _ = _call_cpp_radar(mod, plan_tile, site_p, atm, radar_params)
    for _ in range(num_repeats):
        t0 = time.perf_counter()
        _ = _call_cpp_radar(mod, plan_tile, site_p, atm, radar_params)
        cpp_plan_times.append((time.perf_counter() - t0) * 1000.0)

    # --- 3. Full operational tile latency (1000 x 1000 @ 30 m) ---
    sr_f, sc_f = full_tile.shape[0] // 2, full_tile.shape[1] // 2
    site_f = SensorSite(row=sr_f, col=sc_f, kind="radar")
    site_fe = SensorSite(row=sr_f, col=sc_f, kind="eoir")

    # Python single run (it is much slower on 1000x1000)
    t0 = time.perf_counter()
    py_full_rad = evaluate_radar_site(full_tile, site_f, atm, radar_params)
    py_full_ms = (time.perf_counter() - t0) * 1000.0

    # C++17 warmup + timed repeats
    cpp_full_rad = _call_cpp_radar(mod, full_tile, site_f, atm, radar_params)
    cpp_full_times = []
    for _ in range(num_repeats):
        t0 = time.perf_counter()
        _ = _call_cpp_radar(mod, full_tile, site_f, atm, radar_params)
        cpp_full_times.append((time.perf_counter() - t0) * 1000.0)

    cpp_eoir_full_times = []
    _ = _call_cpp_eoir(mod, full_tile, site_fe, atm, eoir_params)
    for _ in range(num_repeats):
        t0 = time.perf_counter()
        _ = _call_cpp_eoir(mod, full_tile, site_fe, atm, eoir_params)
        cpp_eoir_full_times.append((time.perf_counter() - t0) * 1000.0)

    full_cov_diff = float(
        abs(
            np.mean(py_full_rad >= coverage_threshold)
            - np.mean(cpp_full_rad >= coverage_threshold)
        )
    )
    full_max_diff = float(np.max(np.abs(py_full_rad - cpp_full_rad)))

    cpp_full_mean_ms = float(np.mean(cpp_full_times))
    cpp_full_best_ms = float(np.min(cpp_full_times))
    py_plan_mean_ms = float(np.mean(py_plan_times))
    cpp_plan_mean_ms = float(np.mean(cpp_plan_times))

    metrics = {
        "cpp_available": True,
        "plan_grid": list(plan_tile.shape),
        "full_grid": list(full_tile.shape),
        "radar_parity_max_abs_diff": rad_max_diff,
        "radar_parity_coverage_diff": rad_cov_diff,
        "eoir_parity_max_abs_diff": eoir_max_diff,
        "eoir_parity_coverage_diff": eoir_cov_diff,
        "full_parity_max_abs_diff": full_max_diff,
        "full_parity_coverage_diff": full_cov_diff,
        "py_plan_mean_ms": py_plan_mean_ms,
        "cpp_plan_mean_ms": cpp_plan_mean_ms,
        "plan_speedup_x": py_plan_mean_ms / max(cpp_plan_mean_ms, 1e-6),
        "py_full_radar_ms": py_full_ms,
        "cpp_full_radar_mean_ms": cpp_full_mean_ms,
        "cpp_full_radar_best_ms": cpp_full_best_ms,
        "cpp_full_eoir_mean_ms": float(np.mean(cpp_eoir_full_times)),
        "full_speedup_x": py_full_ms / max(cpp_full_mean_ms, 1e-6),
    }
    return metrics, rad_diff.ravel()
