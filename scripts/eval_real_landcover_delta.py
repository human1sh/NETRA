"""Download tiny 30x30 km ESA WorldCover 10m crops via /vsicurl/ and measure
EXACT site-shift & coverage delta vs elevation-derived land cover in NETRA.

Uses public AWS S3 COGs (zero login, zero shadow-as-water error):
  - ladakh_ridge:     ESA_WorldCover_10m_2021_v200_N33E075_Map.tif
  - arunachal_valley: ESA_WorldCover_10m_2021_v200_N27E093_Map.tif

Saves:
  - data/worldcover/<aoi>_worldcover_10m.tif
  - outputs/real_landcover_delta.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import yaml
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from netra.atmosphere import load_atmosphere_state  # noqa: E402
from netra.dem import load_aoi_tile  # noqa: E402
from netra.optimizer import build_candidate_pool, optimize_netra  # noqa: E402
from netra.propagation import EOIRParams, RadarParams  # noqa: E402

URLS = {
    "ladakh_ridge": "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N33E075_Map.tif",
    "arunachal_valley": "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N27E093_Map.tif",
}
WC_NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 70: "snow", 80: "water", 90: "wetland", 100: "moss"}


def _fetch_crop(aoi_name: str, lat_c: float, lon_c: float, size_m: float, out_tif: Path) -> Path:
    half_lat = (size_m * 0.55) / 111_320.0
    half_lon = (size_m * 0.55) / (111_320.0 * max(float(np.cos(np.deg2rad(lat_c))), 0.2))
    bounds = (lon_c - half_lon, lat_c - half_lat, lon_c + half_lon, lat_c + half_lat)
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    if out_tif.exists() and out_tif.stat().st_size > 10_000:
        return out_tif
    with rasterio.open(URLS[aoi_name]) as src:
        win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win)
        prof = src.profile.copy()
        prof.update(height=arr.shape[0], width=arr.shape[1], transform=src.window_transform(win), compress="lzw")
        with rasterio.open(out_tif, "w", **prof) as dst:
            dst.write(arr, 1)
    return out_tif


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    grid = cfg["grid"]
    size_m = float(grid["size_m"])
    plan_res = float(grid["opt_resolution_m"])
    stride = int(grid["candidate_stride"])
    edge_margin = int(grid["edge_margin_cells"])
    seed = int(grid.get("seed", 42))
    cov_thr = float(cfg["project"]["coverage_threshold"])
    opt_cfg = {**cfg["optimizer"], "use_local_swap": False, "sa_iterations": 0}
    max_slope = float(opt_cfg.get("max_deployable_slope_deg", 25.0))

    radar = RadarParams.from_config(cfg["sensors"]["radar"])
    eoir = EOIRParams.from_config(cfg["sensors"]["eoir"])
    n_radar = int(cfg["sensors"]["radar"]["count"])
    n_eoir = int(cfg["sensors"]["eoir"]["count"])
    cache_dir = ROOT / "data" / "cache"

    out: dict[str, Any] = {}
    for aoi_name, aoi_cfg in cfg["aois"].items():
        lat_c = float(aoi_cfg["lat_center"])
        lon_c = float(aoi_cfg["lon_center"])
        wc_tif = _fetch_crop(aoi_name, lat_c, lon_c, size_m, ROOT / "data" / "worldcover" / f"{aoi_name}_worldcover_10m.tif")
        atmo = load_atmosphere_state(str(aoi_cfg["default_season"]), cfg["atmosphere"])

        t_synth = load_aoi_tile(aoi_name, aoi_cfg, size_m, plan_res, seed=seed, try_real_dem=True, cache_dir=cache_dir)
        t_real = load_aoi_tile(aoi_name, aoi_cfg, size_m, plan_res, seed=seed, try_real_dem=True, cache_dir=cache_dir, landcover_tif=wc_tif)

        p_synth = build_candidate_pool(t_synth, atmo, radar, eoir, stride=stride, edge_margin_cells=edge_margin, max_deployable_slope_deg=max_slope)
        p_real = build_candidate_pool(t_real, atmo, radar, eoir, stride=stride, edge_margin_cells=edge_margin, max_deployable_slope_deg=max_slope)

        r_synth = optimize_netra(p_synth, t_synth.priority_mask, n_radar, n_eoir, opt_cfg, coverage_threshold=cov_thr, seed=seed)
        r_real = optimize_netra(p_real, t_real.priority_mask, n_radar, n_eoir, opt_cfg, coverage_threshold=cov_thr, seed=seed)

        s_synth = {(s.kind, s.row, s.col) for s in r_synth.sites}
        s_real = {(s.kind, s.row, s.col) for s in r_real.sites}
        unchanged = len(s_synth & s_real)

        # Class distribution of real WorldCover on the planning grid
        vals, cnts = np.unique(t_real.landcover_code, return_counts=True)
        tot = int(cnts.sum())
        dist = {WC_NAMES.get(int(v), str(int(v))): round(100.0 * int(c) / tot, 2) for v, c in zip(vals, cnts, strict=True)}

        row = {
            "source_real": t_real.source,
            "worldcover_tif": str(wc_tif.relative_to(ROOT)),
            "worldcover_distribution_pct": dist,
            "mean_clutter_db_elev_proxy": round(float(t_synth.clutter_db.mean()), 2),
            "mean_clutter_db_worldcover": round(float(t_real.clutter_db.mean()), 2),
            "coverage_elev_proxy_pct": round(100.0 * r_synth.evaluation.coverage_frac, 2),
            "coverage_worldcover_pct": round(100.0 * r_real.evaluation.coverage_frac, 2),
            "coverage_delta_pp": round(100.0 * (r_real.evaluation.coverage_frac - r_synth.evaluation.coverage_frac), 2),
            "sites_total": len(s_real),
            "sites_unchanged": unchanged,
            "sites_changed": len(s_real) - unchanged,
            "sites_elev_proxy": [[s.kind, int(s.row), int(s.col)] for s in r_synth.sites],
            "sites_worldcover": [[s.kind, int(s.row), int(s.col)] for s in r_real.sites],
        }
        out[aoi_name] = row
        print(
            f"=== {aoi_name} === cov elev={row['coverage_elev_proxy_pct']:.2f}% -> real WC={row['coverage_worldcover_pct']:.2f}%"
            f" ({row['coverage_delta_pp']:+.2f} pp) | clutter={row['mean_clutter_db_elev_proxy']:.2f} -> {row['mean_clutter_db_worldcover']:.2f} dB"
            f" | sites changed={row['sites_changed']}/{row['sites_total']}"
        )
        print("  real WC:", dist)

    (ROOT / "outputs" / "real_landcover_delta.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
