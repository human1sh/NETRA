#!/usr/bin/env python3
"""Evaluate NETRA on 2 additional real ISRO CartoDEM 30 m regimes (coastal & desert).

Expands validation from 2 Himalayan AOIs (Ladakh, Arunachal) to 4 contrasting Indian
terrain regimes:
  - vizag_coast      : P5_PAN_CD_N17_000_E083_000_30m (coastal hills + bay plains)
  - jaisalmer_desert : P5_PAN_CD_N27_000_E071_000_30m (flat arid Thar desert)

Saves: outputs/extra_aois_eval.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from netra.atmosphere import load_atmosphere_state  # noqa: E402
from netra.dem import load_aoi_tile  # noqa: E402
from netra.optimizer import (  # noqa: E402
    build_candidate_pool,
    optimize_highest_peak,
    optimize_netra,
    optimize_random_baseline,
)
from netra.propagation import EOIRParams, RadarParams  # noqa: E402


EXTRA_AOIS = {
    "vizag_coast": {
        "label": "Visakhapatnam Coastal Hills",
        "regime": "coastal",
        "lat_center": 17.72,
        "lon_center": 83.28,
        "cartodem_id": "P5_PAN_CD_N17_000_E083_000_30m",
        "base_elevation_m": 20.0,
        "relief_m": 450.0,
        "default_season": "monsoon_degraded",
        "priority_min_elev_offset_m": -50.0,
    },
    "jaisalmer_desert": {
        "label": "Jaisalmer Arid Desert",
        "regime": "desert_arid",
        "lat_center": 27.35,
        "lon_center": 71.35,
        "cartodem_id": "P5_PAN_CD_N27_000_E071_000_30m",
        "base_elevation_m": 200.0,
        "relief_m": 120.0,
        "default_season": "clear_p50",
        "priority_min_elev_offset_m": -50.0,
    },
}


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    grid_cfg = cfg["grid"]
    size_m = float(grid_cfg["size_m"])
    plan_res = float(grid_cfg["opt_resolution_m"])
    stride = int(grid_cfg["candidate_stride"])
    edge_margin = int(grid_cfg["edge_margin_cells"])
    seed = int(grid_cfg.get("seed", 42))

    radar = RadarParams.from_config(cfg["sensors"]["radar"])
    eoir = EOIRParams.from_config(cfg["sensors"]["eoir"])
    n_radar = int(cfg["sensors"]["radar"]["count"])
    n_eoir = int(cfg["sensors"]["eoir"]["count"])
    opt_cfg = cfg["optimizer"]
    cov_thr = float(cfg["project"]["coverage_threshold"])
    max_slope = float(opt_cfg.get("max_deployable_slope_deg", 25.0))
    min_sep = float(opt_cfg.get("min_site_separation_m", 1800.0))
    dm_w = float(opt_cfg.get("dual_modal_weight", 0.15))
    atm_cfg = cfg["atmosphere"]
    cache_dir = ROOT / "data" / "cache"

    results: dict[str, Any] = {}
    for aoi_name, aoi_cfg in EXTRA_AOIS.items():
        tile = load_aoi_tile(
            aoi_name=aoi_name,
            aoi_cfg=aoi_cfg,
            size_m=size_m,
            resolution_m=plan_res,
            seed=seed,
            try_real_dem=True,
            cache_dir=cache_dir,
        )
        atmo = load_atmosphere_state(str(aoi_cfg["default_season"]), atm_cfg)
        pool = build_candidate_pool(
            tile,
            atmo,
            radar,
            eoir,
            stride=stride,
            edge_margin_cells=edge_margin,
            max_deployable_slope_deg=max_slope,
        )
        _, rnd_stats = optimize_random_baseline(
            pool, tile.priority_mask, n_radar, n_eoir, n_seeds=20, min_sep_m=min_sep, coverage_threshold=cov_thr, seed=seed
        )
        pk = optimize_highest_peak(pool, tile.priority_mask, n_radar, n_eoir, min_sep_m=min_sep, coverage_threshold=cov_thr)
        cfg_greedy = {**opt_cfg, "use_local_swap": False, "sa_iterations": 0}
        cfg_full = {**opt_cfg, "use_local_swap": True}
        r_greedy = optimize_netra(pool, tile.priority_mask, n_radar, n_eoir, cfg_greedy, coverage_threshold=cov_thr, seed=seed)
        r_full = optimize_netra(pool, tile.priority_mask, n_radar, n_eoir, cfg_full, coverage_threshold=cov_thr, seed=seed)
        elev = tile.elevation_m
        results[aoi_name] = {
            "source": tile.source,
            "cartodem_id": aoi_cfg["cartodem_id"],
            "season": aoi_cfg["default_season"],
            "elev_min_m": round(float(np.nanmin(elev)), 1),
            "elev_max_m": round(float(np.nanmax(elev)), 1),
            "n_candidates": int(pool.n_candidates),
            "random_mean_cov_pct": round(100.0 * float(rnd_stats["coverage_mean"]), 2),
            "highest_peak_cov_pct": round(100.0 * float(pk.evaluation.coverage_frac), 2),
            "plain_greedy_cov_pct": round(100.0 * float(r_greedy.evaluation.coverage_frac), 2),
            "full_netra_cov_pct": round(100.0 * float(r_full.evaluation.coverage_frac), 2),
            "gain_swap_sa_pp": round(100.0 * (float(r_full.evaluation.coverage_frac) - float(r_greedy.evaluation.coverage_frac)), 2),
        }
        r = results[aoi_name]
        print(
            f"{aoi_name:18s} ({r['source']}) | elev [{r['elev_min_m']}, {r['elev_max_m']}] m | "
            f"rand={r['random_mean_cov_pct']}% peak={r['highest_peak_cov_pct']}% "
            f"greedy={r['plain_greedy_cov_pct']}% full={r['full_netra_cov_pct']}% (Δ={r['gain_swap_sa_pp']:+.2f} pp)"
        )

    out_path = ROOT / "outputs" / "extra_aois_eval.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
