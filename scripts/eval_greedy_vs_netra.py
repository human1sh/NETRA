"""Compare Plain Greedy vs Full NETRA (Greedy + 1-Swap + Simulated Annealing).

Measures the exact incremental coverage gain from 1-swap local search and SA
over plain submodular greedy selection on real ISRO CartoDEM 30 m tiles.
Saves: outputs/greedy_ablation.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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
    atm_cfg = cfg["atmosphere"]
    cache_dir = ROOT / "data" / "cache"

    out: dict[str, Any] = {}
    for aoi_name, aoi_cfg in cfg["aois"].items():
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
        min_sep_m = float(opt_cfg.get("min_site_separation_m", 1800.0))
        _, rnd_stats = optimize_random_baseline(
            pool, tile.priority_mask, n_radar, n_eoir, n_seeds=20, min_sep_m=min_sep_m, coverage_threshold=cov_thr, seed=seed
        )
        pk = optimize_highest_peak(pool, tile.priority_mask, n_radar, n_eoir, min_sep_m=min_sep_m, coverage_threshold=cov_thr)

        cfg_greedy = {**opt_cfg, "use_local_swap": False, "sa_iterations": 0}
        cfg_swap = {**opt_cfg, "use_local_swap": True, "sa_iterations": 0}
        cfg_full = {**opt_cfg, "use_local_swap": True}

        r_greedy = optimize_netra(pool, tile.priority_mask, n_radar, n_eoir, cfg_greedy, coverage_threshold=cov_thr, seed=seed)
        r_swap = optimize_netra(pool, tile.priority_mask, n_radar, n_eoir, cfg_swap, coverage_threshold=cov_thr, seed=seed)
        r_full = optimize_netra(pool, tile.priority_mask, n_radar, n_eoir, cfg_full, coverage_threshold=cov_thr, seed=seed)

        row = {
            "source": tile.source,
            "n_candidates": int(pool.n_candidates),
            "random_mean_pct": round(100.0 * rnd_stats["coverage_mean"], 2),
            "highest_peak_pct": round(100.0 * pk.evaluation.coverage_frac, 2),
            "plain_greedy_pct": round(100.0 * r_greedy.evaluation.coverage_frac, 2),
            "greedy_plus_1swap_pct": round(100.0 * r_swap.evaluation.coverage_frac, 2),
            "full_netra_swap_sa_pct": round(100.0 * r_full.evaluation.coverage_frac, 2),
            "gain_swap_over_greedy_pp": round(100.0 * (r_swap.evaluation.coverage_frac - r_greedy.evaluation.coverage_frac), 2),
            "gain_sa_over_swap_pp": round(100.0 * (r_full.evaluation.coverage_frac - r_swap.evaluation.coverage_frac), 2),
        }
        out[aoi_name] = row
        print(
            f"{aoi_name:18s} | rand={row['random_mean_pct']:5.2f}% peak={row['highest_peak_pct']:5.2f}% "
            f"| greedy={row['plain_greedy_pct']:5.2f}% +1swap={row['greedy_plus_1swap_pct']:5.2f}% "
            f"full={row['full_netra_swap_sa_pct']:5.2f}% "
            f"(swap {row['gain_swap_over_greedy_pp']:+.2f} pp, SA {row['gain_sa_over_swap_pp']:+.2f} pp)"
        )

    out_path = ROOT / "outputs" / "greedy_ablation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
