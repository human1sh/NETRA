"""Build slope-masked, shadow-corrected 100% ISRO LISS-3 L2 land-cover GeoTIFFs
aligned to the exact 30x30 km NETRA CartoDEM AOIs, and compare:
  1. Elevation-derived proxy
  2. ESA WorldCover 10 m (non-ISRO independent cross-check)
  3. Real ISRO ResourceSat-2A LISS-3 L2 (shadow-corrected via CartoDEM slope!)

Saves:
  - data/isro/liss3_centered/<aoi>_isro_landcover.tif
  - outputs/isro_100pct_landcover_comparison.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import yaml
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from netra.atmosphere import load_atmosphere_state  # noqa: E402
from netra.dem import compute_slope_deg, load_aoi_tile  # noqa: E402
from netra.optimizer import build_candidate_pool, optimize_netra  # noqa: E402
from netra.propagation import EOIRParams, RadarParams  # noqa: E402

NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 70: "snow", 80: "water"}


def _reproject_band(path: Path, dst_wgs: tuple[float, float, float, float], shape: tuple[int, int]) -> tuple[np.ndarray, Any, Any]:
    h, w = shape
    with rasterio.open(path) as src:
        dst_bounds = transform_bounds("EPSG:4326", src.crs, *dst_wgs)
        dst_tf = from_bounds(*dst_bounds, w, h)
        out = np.zeros((h, w), dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=out,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_tf,
            dst_crs=src.crs,
            resampling=Resampling.bilinear,
        )
        return out, dst_tf, src.crs


def build_isro_lc(aoi_name: str, scene_dir: Path, lat_c: float, lon_c: float, size_m: float, slope_deg: np.ndarray, out_tif: Path) -> dict[str, Any]:
    half_lat = (size_m * 0.5) / 111_320.0
    half_lon = (size_m * 0.5) / (111_320.0 * max(float(np.cos(np.deg2rad(lat_c))), 0.2))
    dst_wgs = (lon_c - half_lon, lat_c - half_lat, lon_c + half_lon, lat_c + half_lat)
    shape = slope_deg.shape

    b2, tf, crs = _reproject_band(list(scene_dir.rglob("BAND2.tif"))[0], dst_wgs, shape)
    b3, _, _ = _reproject_band(list(scene_dir.rglob("BAND3.tif"))[0], dst_wgs, shape)
    b4, _, _ = _reproject_band(list(scene_dir.rglob("BAND4.tif"))[0], dst_wgs, shape)
    b5, _, _ = _reproject_band(list(scene_dir.rglob("BAND5.tif"))[0], dst_wgs, shape)

    valid = (b2 > 0) & (b3 > 0) & (b4 > 0) & (b5 > 0)
    scale = max(float(np.percentile(b2[valid], 99.5)), 1.0)
    gn, rn, nn, sn = b2 / scale, b3 / scale, b4 / scale, b5 / scale

    eps = 1e-6
    ndvi = (nn - rn) / (nn + rn + eps)
    mndwi = (gn - sn) / (gn + sn + eps)

    lc = np.full(shape, 60, dtype=np.uint8)
    lc[ndvi > 0.12] = 30  # grassland
    lc[ndvi > 0.25] = 20  # shrubland
    lc[ndvi > 0.40] = 10  # dense forest / tree cover
    # Snow/ice: high NDSI (MNDWI) AND genuinely bright green band (not dark shadow!)
    lc[(mndwi > 0.35) & (gn > 0.35)] = 70
    # Shadow-corrected water: high MNDWI, dark NIR, AND physically flat slope (< 5 deg from CartoDEM!)
    lc[(mndwi > 0.20) & (nn < 0.18) & (slope_deg < 5.0)] = 80

    # Clean nodata fallback
    lc[~valid] = 60

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_tif, "w", driver="GTiff", height=shape[0], width=shape[1], count=1,
        dtype="uint8", crs=crs, transform=tf, compress="lzw",
    ) as dst:
        dst.write(lc, 1)

    vals, cnts = np.unique(lc[valid], return_counts=True)
    tot = int(cnts.sum())
    dist = {NAMES.get(int(v), str(int(v))): round(100.0 * int(c) / max(tot, 1), 2) for v, c in zip(vals, cnts, strict=True)}
    return {
        "scene_id": list(scene_dir.rglob("BAND2.tif"))[0].parent.name,
        "valid_pct": round(100.0 * float(valid.mean()), 2),
        "ndvi_median": round(float(np.median(ndvi[valid])), 3),
        "distribution_pct": dist,
    }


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
        lat_c, lon_c = float(aoi_cfg["lat_center"]), float(aoi_cfg["lon_center"])
        atmo = load_atmosphere_state(str(aoi_cfg["default_season"]), cfg["atmosphere"])
        # Base CartoDEM tile for slope masking
        t_base = load_aoi_tile(aoi_name, aoi_cfg, size_m, plan_res, seed=seed, try_real_dem=True, cache_dir=cache_dir)
        slope_deg = compute_slope_deg(t_base.elevation_m, plan_res)

        sdir = ROOT / "data" / "isro" / "liss3_centered" / aoi_name
        isro_tif = ROOT / "data" / "isro" / "liss3_centered" / f"{aoi_name}_isro_landcover.tif"
        lc_meta = build_isro_lc(aoi_name, sdir, lat_c, lon_c, size_m, slope_deg, isro_tif)

        t_isro = load_aoi_tile(aoi_name, aoi_cfg, size_m, plan_res, seed=seed, try_real_dem=True, cache_dir=cache_dir, landcover_tif=isro_tif)
        wc_tif = ROOT / "data" / "worldcover" / f"{aoi_name}_worldcover_10m.tif"
        t_wc = load_aoi_tile(aoi_name, aoi_cfg, size_m, plan_res, seed=seed, try_real_dem=True, cache_dir=cache_dir, landcover_tif=wc_tif)

        p_isro = build_candidate_pool(t_isro, atmo, radar, eoir, stride=stride, edge_margin_cells=edge_margin, max_deployable_slope_deg=max_slope)
        p_wc = build_candidate_pool(t_wc, atmo, radar, eoir, stride=stride, edge_margin_cells=edge_margin, max_deployable_slope_deg=max_slope)
        r_isro = optimize_netra(p_isro, t_isro.priority_mask, n_radar, n_eoir, opt_cfg, coverage_threshold=cov_thr, seed=seed)
        r_wc = optimize_netra(p_wc, t_wc.priority_mask, n_radar, n_eoir, opt_cfg, coverage_threshold=cov_thr, seed=seed)

        # Clutter correlation between 100% ISRO LISS-3 and ESA WorldCover 10m
        s_isro = {(s.kind, s.row, s.col) for s in r_isro.sites}
        s_wc = {(s.kind, s.row, s.col) for s in r_wc.sites}
        corr = float(np.corrcoef(t_isro.clutter_db.ravel(), t_wc.clutter_db.ravel())[0, 1])

        row = {
            "isro_scene_id": lc_meta["scene_id"],
            "valid_overlap_pct": lc_meta["valid_pct"],
            "ndvi_median": lc_meta["ndvi_median"],
            "isro_distribution_pct": lc_meta["distribution_pct"],
            "mean_clutter_db_isro": round(float(t_isro.clutter_db.mean()), 2),
            "mean_clutter_db_wc": round(float(t_wc.clutter_db.mean()), 2),
            "clutter_corr_vs_wc": round(corr, 3) if np.isfinite(corr) else None,
            "coverage_isro_100pct": round(100.0 * r_isro.evaluation.coverage_frac, 2),
            "coverage_wc_pct": round(100.0 * r_wc.evaluation.coverage_frac, 2),
            "sites_matching_wc": f"{len(s_isro & s_wc)}/{len(s_isro)}",
        }
        out[aoi_name] = row
        print(f"=== {aoi_name} ({row['isro_scene_id']}, valid={row['valid_overlap_pct']}%) ===")
        print(f"  ISRO 100%: cov={row['coverage_isro_100pct']:.2f}% clutter={row['mean_clutter_db_isro']:.2f} dB | WC: cov={row['coverage_wc_pct']:.2f}% clutter={row['mean_clutter_db_wc']:.2f} dB | corr={row['clutter_corr_vs_wc']} | sites={row['sites_matching_wc']}")
        print(f"  ISRO dist: {row['isro_distribution_pct']}")

    (ROOT / "outputs" / "isro_100pct_landcover_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
