"""NETRA Harder Optimizer Stress Test + 1-Page Siting Brief Generator.

1. Stress-tests plain greedy vs greedy+1-swap vs full (1-swap+SA) under harder
   constraints: more sensors (n_radar=4, n_eoir=3) and stricter min separation (2,400 m).
2. Writes a clean 1-page siting brief per AOI: outputs/siting_brief_<aoi>.md.
Saves: outputs/optimizer_stress_test.json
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
from netra.optimizer import build_candidate_pool, optimize_highest_peak, optimize_netra  # noqa: E402
from netra.propagation import EOIRParams, RadarParams  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    grid = cfg["grid"]
    radar = RadarParams.from_config(cfg["sensors"]["radar"])
    eoir = EOIRParams.from_config(cfg["sensors"]["eoir"])
    opt_cfg = cfg["optimizer"]
    cov_thr = float(cfg["project"]["coverage_threshold"])
    seed = int(grid.get("seed", 42))
    out: dict[str, Any] = {}

    for aoi_name, aoi_cfg in cfg["aois"].items():
        tile = load_aoi_tile(
            aoi_name=aoi_name, aoi_cfg=aoi_cfg,
            size_m=float(grid["size_m"]), resolution_m=float(grid["opt_resolution_m"]),
            seed=seed, try_real_dem=True, cache_dir=ROOT / "data" / "cache",
        )
        atmo = load_atmosphere_state(str(aoi_cfg["default_season"]), cfg["atmosphere"])
        pool = build_candidate_pool(
            tile, atmo, radar, eoir,
            stride=int(grid["candidate_stride"]),
            edge_margin_cells=int(grid["edge_margin_cells"]),
            max_deployable_slope_deg=float(opt_cfg.get("max_deployable_slope_deg", 25.0)),
        )
        hard_cfg = {**opt_cfg, "min_site_separation_m": 2400.0}
        n_r, n_e = 4, 3
        pk = optimize_highest_peak(pool, tile.priority_mask, n_r, n_e, min_sep_m=2400.0, coverage_threshold=cov_thr)
        rg = optimize_netra(pool, tile.priority_mask, n_r, n_e, {**hard_cfg, "use_local_swap": False, "sa_iterations": 0}, coverage_threshold=cov_thr, seed=seed)
        rs = optimize_netra(pool, tile.priority_mask, n_r, n_e, {**hard_cfg, "use_local_swap": True, "sa_iterations": 0}, coverage_threshold=cov_thr, seed=seed)
        rf = optimize_netra(pool, tile.priority_mask, n_r, n_e, {**hard_cfg, "use_local_swap": True}, coverage_threshold=cov_thr, seed=seed)

        row = {
            "n_radar": n_r, "n_eoir": n_e, "min_sep_m": 2400.0,
            "highest_peak_pct": round(100.0 * pk.evaluation.coverage_frac, 2),
            "plain_greedy_pct": round(100.0 * rg.evaluation.coverage_frac, 2),
            "greedy_plus_1swap_pct": round(100.0 * rs.evaluation.coverage_frac, 2),
            "full_swap_sa_pct": round(100.0 * rf.evaluation.coverage_frac, 2),
            "blind_zone_pct": round(100.0 * (1.0 - rf.evaluation.coverage_frac), 2),
            "swap_gain_pp": round(100.0 * (rs.evaluation.coverage_frac - rg.evaluation.coverage_frac), 2),
            "sa_gain_pp": round(100.0 * (rf.evaluation.coverage_frac - rs.evaluation.coverage_frac), 2),
        }
        out[aoi_name] = row
        print(f"{aoi_name:18s} | peak={row['highest_peak_pct']:5.2f}% greedy={row['plain_greedy_pct']:5.2f}% +1swap={row['greedy_plus_1swap_pct']:5.2f}% full={row['full_swap_sa_pct']:5.2f}% (swap {row['swap_gain_pp']:+.2f}, SA {row['sa_gain_pp']:+.2f} pp)")

        # Write 1-page siting brief
        site_lines = [f"| {i+1} | `{s.kind}` | `({s.row}, {s.col})` | `{float(tile.elevation_m[s.row, s.col]):.1f} m` |" for i, s in enumerate(rf.sites)]
        brief = "\n".join([
            f"# NETRA 1-Page Siting Brief — {aoi_name}",
            "",
            f"- **Terrain source:** `{tile.source}` ({tile.shape[0]}×{tile.shape[1]} @ {tile.resolution_m:.0f} m)",
            f"- **Weather envelope:** `{atmo.label}` (single-date `INSAT-3DR` snapshot)",
            f"- **Asset budget:** `{n_r}` radars + `{n_e}` EO-IR sensors (`min_sep = 2,400 m`, `P_joint >= {cov_thr:.2f}`)",
            f"- **Covered / Blind zone:** **`{row['full_swap_sa_pct']:.2f}%` covered** · **`{row['blind_zone_pct']:.2f}%` blind zone** (vs Highest-Peak `{row['highest_peak_pct']:.2f}%`)",
            f"- **Optimizer check:** Plain greedy `{row['plain_greedy_pct']:.2f}%` vs +1-swap `{row['greedy_plus_1swap_pct']:.2f}%` (`{row['swap_gain_pp']:+.2f} pp`) vs +SA `{row['full_swap_sa_pct']:.2f}%` (`{row['sa_gain_pp']:+.2f} pp`)",
            "",
            "## Recommended Sites (Grid Coordinates)",
            "| # | Sensor | `(row, col)` | Elevation |",
            "|---:|---|---:|---:|",
            *site_lines,
            "",
            "## Assumptions & What This Does Not Show",
            "- Land cover/clutter defaults to elevation-threshold proxy until calibrated reflectance/WorldCover raster is passed via `--landcover-tif`.",
            "- Weather uses a 5-date nocturnal `INSAT-3DR` sample (`01–20 Jul 2025, 23:45 UTC`), not full-year climatology.",
            "- Sensor parameters use generic unclassified radar/LWIR envelopes (no restricted system specs).",
            "",
        ])
        (ROOT / "outputs" / f"siting_brief_{aoi_name}.md").write_text(brief, encoding="utf-8")

    (ROOT / "outputs" / "optimizer_stress_test.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
