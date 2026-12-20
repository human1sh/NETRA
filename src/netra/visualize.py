"""Publication-grade numbered diagnostic figures for NETRA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

from .atmosphere import (
    AtmosphereState,
    itu_p838_rain_attenuation_db_per_km,
    koschmieder_extinction_per_km,
    solar_glare_multiplier,
)
from .dem import TerrainTile, compute_slope_deg
from .optimizer import OptimizationResult
from .propagation import (
    EOIRParams,
    RadarParams,
    SensorSite,
    compute_radial_profile,
    evaluate_radar_site,
)
from .uncertainty import MonteCarloSummary

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def _extent_km(tile: TerrainTile) -> list[float]:
    s = tile.size_m / 1000.0
    return [0.0, s, s, 0.0]


def _plot_sites(ax: plt.Axes, sites: list[SensorSite], res_m: float, label_once: bool = False) -> None:
    rad_labeled = False
    eo_labeled = False
    for s in sites:
        x_km = (s.col + 0.5) * res_m / 1000.0
        y_km = (s.row + 0.5) * res_m / 1000.0
        if s.kind == "radar":
            lbl = "Radar" if (label_once and not rad_labeled) else None
            ax.scatter([x_km], [y_km], s=78, c="#00E5FF", edgecolors="#06131F", linewidths=1.1, marker="^", zorder=5, label=lbl)
            rad_labeled = True
        else:
            lbl = "EO-IR" if (label_once and not eo_labeled) else None
            ax.scatter([x_km], [y_km], s=68, c="#FFB300", edgecolors="#1A1200", linewidths=1.1, marker="o", zorder=5, label=lbl)
            eo_labeled = True


def _hillshade(elev: np.ndarray) -> np.ndarray:
    ls = LightSource(azdeg=315, altdeg=40)
    return ls.hillshade(elev, vert_exag=2.0, dx=1.0, dy=1.0)


def fig01_terrain_and_clutter(
    tiles: dict[str, TerrainTile],
    out_path: Path,
) -> None:
    names = list(tiles.keys())
    fig, axes = plt.subplots(2, len(names), figsize=(6.0 * len(names), 8.2))
    if len(names) == 1:
        axes = axes[:, None]
    for col, name in enumerate(names):
        tile = tiles[name]
        ext = _extent_km(tile)
        hs = _hillshade(tile.elevation_m)
        ax0 = axes[0, col]
        ax0.imshow(hs, cmap="gray", extent=ext, alpha=0.55)
        im0 = ax0.imshow(tile.elevation_m, cmap="terrain", extent=ext, alpha=0.68)
        ax0.set_title(f"{tile.label} — Elevation (m)\n[{tile.source}]")
        ax0.set_xlabel("East (km)")
        ax0.set_ylabel("South (km)")
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03, label="m ASL")

        ax1 = axes[1, col]
        im1 = ax1.imshow(tile.clutter_db, cmap="magma_r", vmin=0.0, vmax=6.0, extent=ext)
        ax1.set_title(f"{tile.label} — Clutter Proxy (dB)\n[elevation-stratified landcover]")
        ax1.set_xlabel("East (km)")
        ax1.set_ylabel("South (km)")
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, label="dB")

    fig.subplots_adjust(hspace=0.42, wspace=0.28)
    fig.suptitle("NETRA Operational AOIs: ISRO CartoDEM 30 m Relief & Clutter Proxy", fontsize=12.5, fontweight="bold", y=1.01)
    fig.savefig(out_path)
    plt.close(fig)


def fig02_coverage_comparison(
    tile: TerrainTile,
    rand_res: OptimizationResult,
    peak_res: OptimizationResult,
    netra_res: OptimizationResult,
    season_label: str,
    out_path: Path,
) -> None:
    ext = _extent_km(tile)
    hs = _hillshade(tile.elevation_m)
    panels = [
        ("Random Feasible (Median)", rand_res),
        ("Naive Highest-Peak Siting", peak_res),
        ("NETRA Physics-Optimized", netra_res),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharex=True, sharey=True)
    for i, (title, res) in enumerate(panels):
        ax = axes[i]
        ax.imshow(hs, cmap="gray", extent=ext, alpha=0.45)
        im = ax.imshow(res.evaluation.p_joint, cmap="viridis", vmin=0.0, vmax=1.0, extent=ext, alpha=0.78)
        _plot_sites(ax, res.sites, tile.resolution_m, label_once=(i == 2))
        cov_pct = 100.0 * res.evaluation.coverage_frac
        bz_pct = 100.0 * res.evaluation.blind_zone_frac
        ax.set_title(f"{title}\nCov≥0.80: {cov_pct:.1f}%  |  Blind: {bz_pct:.1f}%")
        ax.set_xlabel("East (km)")
        if i == 0:
            ax.set_ylabel("South (km)")
        if i == 2:
            ax.legend(loc="lower right", framealpha=0.85)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.86, pad=0.02, label="Joint Detection P_joint(x, y)")
    cbar.ax.axhline(0.80, color="red", lw=1.3, ls="--")
    fig.suptitle(f"Multi-Sensor Coverage Comparison — {tile.label} ({season_label})", fontsize=12.5, fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)


def fig03_blind_zone_delta(
    tile: TerrainTile,
    peak_res: OptimizationResult,
    netra_res: OptimizationResult,
    out_path: Path,
) -> None:
    ext = _extent_km(tile)
    delta = netra_res.evaluation.p_joint - peak_res.evaluation.p_joint
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))

    im0 = axes[0].imshow(delta, cmap="RdBu", vmin=-0.9, vmax=0.9, extent=ext)
    _plot_sites(axes[0], netra_res.sites, tile.resolution_m, label_once=True)
    axes[0].set_title("ΔP_joint = NETRA − Highest-Peak\n(Blue = Recovered Dead Zones)")
    axes[0].set_xlabel("East (km)")
    axes[0].set_ylabel("South (km)")
    axes[0].legend(loc="lower right", framealpha=0.85)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03, label="ΔP_joint")

    # Binary blind-zone overlay: 0=both covered, 1=only NETRA, 2=only Peak, 3=both blind
    c_n = netra_res.evaluation.p_joint >= 0.80
    c_p = peak_res.evaluation.p_joint >= 0.80
    state = np.zeros_like(c_n, dtype=np.int32)
    state[c_n & ~c_p] = 1
    state[~c_n & c_p] = 2
    state[~c_n & ~c_p] = 3
    cmap = matplotlib.colors.ListedColormap(["#2E7D32", "#00B0FF", "#FF8F00", "#B71C1C"])
    axes[1].imshow(state, cmap=cmap, vmin=0, vmax=3, extent=ext)
    axes[1].set_title("Blind-Zone Recovery Classification (P_joint ≥ 0.80)")
    axes[1].set_xlabel("East (km)")
    patches = [
        matplotlib.patches.Patch(color="#2E7D32", label="Covered by Both"),
        matplotlib.patches.Patch(color="#00B0FF", label=f"Recovered by NETRA ({100*np.mean(state[tile.priority_mask]==1):.1f}%)"),
        matplotlib.patches.Patch(color="#FF8F00", label=f"Peak Only ({100*np.mean(state[tile.priority_mask]==2):.1f}%)"),
        matplotlib.patches.Patch(color="#B71C1C", label=f"Still Blind ({100*np.mean(state[tile.priority_mask]==3):.1f}%)"),
    ]
    axes[1].legend(handles=patches, loc="lower right", framealpha=0.9, fontsize=8.0)

    fig.suptitle(f"Blind-Zone Recovery Analysis — {tile.label}", fontsize=12.5, fontweight="bold", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)


def fig04_dead_zone_cross_section(
    tile: TerrainTile,
    peak_res: OptimizationResult,
    netra_res: OptimizationResult,
    out_path: Path,
) -> None:
    # Choose primary radar from highest-peak and aim across the deepest low cell near it
    p_rad = peak_res.sites[0]
    n_rad = netra_res.sites[0]
    # Pick target point in deepest valley bottom
    valley_idx = int(np.argmin(tile.elevation_m))
    vr, vc = divmod(valley_idx, tile.shape[1])

    prof_p = compute_radial_profile(tile, p_rad.row, p_rad.col, vr, vc, mast_height_m=25.0, target_height_m=30.0)
    prof_n = compute_radial_profile(tile, n_rad.row, n_rad.col, vr, vc, mast_height_m=25.0, target_height_m=30.0)

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=False)
    for ax, prof, title, color in (
        (axes[0], prof_p, "Highest-Peak Radar → Valley Floor (Severe Dead-Zone-Below-Crest)", "#D84315"),
        (axes[1], prof_n, "NETRA Optimal Radar → Valley Floor (Improved Grazing Sightline)", "#0277BD"),
    ):
        dk = prof["dist_km"]
        ax.fill_between(dk, np.min(prof["terrain_m"]) - 80, prof["terrain_m"], color="#6D4C41", alpha=0.55, label="Terrain (4/3-Earth)")
        ax.plot(dk, prof["terrain_m"], color="#3E2723", lw=1.4)
        ax.plot(dk, prof["horizon_m"], color=color, lw=1.6, ls="--", label="LOS Horizon Ray")
        # Shade occluded regions
        occ = ~prof["visible"]
        if np.any(occ):
            ax.fill_between(dk, prof["terrain_m"], prof["horizon_m"], where=occ, color=color, alpha=0.22, label="Masked Blind Zone")
        vis_pct = 100.0 * float(np.mean(prof["visible"]))
        ax.set_title(f"{title}  [Profile Visible: {vis_pct:.1f}%]")
        ax.set_ylabel("Elevation (m)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right")
    axes[1].set_xlabel("Ground Range from Sensor (km)")
    fig.suptitle(f"Terrain Masking & Dead-Zone-Below-Crest Geometry — {tile.label}", fontsize=12.0, fontweight="bold", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)


def fig05_dual_modal_and_redundancy(
    tile: TerrainTile,
    netra_res: OptimizationResult,
    season_label: str,
    out_path: Path,
) -> None:
    ext = _extent_km(tile)
    ev = netra_res.evaluation
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), sharex=True, sharey=True)

    im0 = axes[0].imshow(ev.p_radar, cmap="cividis", vmin=0.0, vmax=1.0, extent=ext)
    _plot_sites(axes[0], [s for s in netra_res.sites if s.kind == "radar"], tile.resolution_m)
    axes[0].set_title(f"Radar Sub-Array P_radar\nMean: {np.mean(ev.p_radar[tile.priority_mask]):.3f}")
    axes[0].set_xlabel("East (km)")
    axes[0].set_ylabel("South (km)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)

    im1 = axes[1].imshow(ev.p_eoir, cmap="plasma", vmin=0.0, vmax=1.0, extent=ext)
    _plot_sites(axes[1], [s for s in netra_res.sites if s.kind == "eoir"], tile.resolution_m)
    axes[1].set_title(f"EO-IR Sub-Array P_eoir ({season_label})\nMean: {np.mean(ev.p_eoir[tile.priority_mask]):.3f}")
    axes[1].set_xlabel("East (km)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)

    im2 = axes[2].imshow(np.clip(ev.coverage_count, 0, 4), cmap="YlGnBu", vmin=0, vmax=4, extent=ext)
    _plot_sites(axes[2], netra_res.sites, tile.resolution_m, label_once=True)
    axes[2].set_title(f"Sensor Redundancy Count (P_d ≥ 0.50)\n≥2 Sensors: {100*ev.redundancy_frac:.1f}%  |  Dual-Modal: {100*ev.diversity_frac:.1f}%")
    axes[2].set_xlabel("East (km)")
    axes[2].legend(loc="lower right", framealpha=0.85)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03, label="# Sensors")

    fig.suptitle(f"Dual-Modal Complementarity & Redundancy — {tile.label}", fontsize=12.5, fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)


def fig06_seasonal_comparison(
    summary_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    labels = [r["label"] for r in summary_rows]
    clear_vals = [100.0 * r["clear_netra_cov"] for r in summary_rows]
    deg_vals = [100.0 * r["degraded_netra_cov"] for r in summary_rows]
    deg_peak = [100.0 * r["degraded_peak_cov"] for r in summary_rows]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - w, clear_vals, width=w, color="#0288D1", label="NETRA — Clear (P50)")
    b2 = ax.bar(x, deg_vals, width=w, color="#00897B", label="NETRA — Seasonal Degraded (P90)")
    b3 = ax.bar(x + w, deg_peak, width=w, color="#E64A19", label="Highest-Peak — Degraded (P90)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Primary Coverage (P_joint ≥ 0.80, %)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    ax.set_title("Seasonal Reliability Envelopes: Clear (P50) vs Degraded (P90)")
    fig.savefig(out_path)
    plt.close(fig)


def fig07_mc_uncertainty(
    mc_netra: MonteCarloSummary,
    mc_peak: MonteCarloSummary,
    aoi_label: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    ax.hist(100.0 * mc_peak.coverage_samples, bins=14, alpha=0.62, color="#E64A19", edgecolor="#3E2723", label=f"Highest-Peak (μ={100*mc_peak.coverage_mean:.1f}%, P10–P90: {100*mc_peak.coverage_p10:.1f}–{100*mc_peak.coverage_p90:.1f}%)")
    ax.hist(100.0 * mc_netra.coverage_samples, bins=14, alpha=0.68, color="#0288D1", edgecolor="#06131F", label=f"NETRA Optimized (μ={100*mc_netra.coverage_mean:.1f}%, P10–P90: {100*mc_netra.coverage_p10:.1f}–{100*mc_netra.coverage_p90:.1f}%)")
    ax.axvline(100.0 * mc_netra.coverage_p50, color="#01579B", lw=1.8, ls="--")
    ax.axvline(100.0 * mc_peak.coverage_p50, color="#BF360C", lw=1.8, ls="--")
    ax.set_xlabel("Coverage Fraction (P_joint ≥ 0.80, %)")
    ax.set_ylabel("Monte Carlo Realizations")
    ax.set_title(f"Monte Carlo Uncertainty (N={mc_netra.n_samples}, DEM ±σ_z + Weather Draws) — {aoi_label}")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.savefig(out_path)
    plt.close(fig)


def fig08_pareto_and_convergence(
    pareto_rows: list[dict[str, float]],
    netra_res: OptimizationResult,
    aoi_label: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    tot = [r["total_sensors"] for r in pareto_rows]
    ncov = [100.0 * r["netra_coverage"] for r in pareto_rows]
    pcov = [100.0 * r["peak_coverage"] for r in pareto_rows]
    labels = [f"{int(r['n_radar'])}R+{int(r['n_eoir'])}E" for r in pareto_rows]

    axes[0].plot(tot, ncov, "-o", color="#0288D1", lw=2.0, label="NETRA Optimized")
    axes[0].plot(tot, pcov, "--s", color="#E64A19", lw=1.8, label="Highest-Peak Baseline")
    for x_i, y_i, lbl in zip(tot, ncov, labels, strict=True):
        axes[0].annotate(lbl, (x_i, y_i), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0)
    axes[0].set_xlabel("Total Sensors (K Radar + M EO-IR)")
    axes[0].set_ylabel("Coverage (P_joint ≥ 0.80, %)")
    axes[0].set_title(f"Budget Pareto Frontier — {aoi_label}")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right")

    steps = [h["step"] for h in netra_res.history]
    objs = [100.0 * h["objective"] for h in netra_res.history]
    covs = [100.0 * h["coverage"] for h in netra_res.history]
    axes[1].plot(steps, objs, "-o", color="#00897B", markersize=4, lw=1.8, label="Composite Objective (×100)")
    axes[1].plot(steps, covs, "--^", color="#6A1B9A", markersize=4, lw=1.6, label="Coverage ≥ 0.80 (%)")
    axes[1].set_xlabel("Optimization Update Step (Greedy → 1-Swap → SA)")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("Optimizer Convergence Trajectory")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right")

    fig.savefig(out_path)
    plt.close(fig)


def fig09_cpp_benchmark_and_parity(
    bench: dict[str, Any],
    abs_diffs: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    cats = ["Plan Grid\n(200×200)", "Full Tile\n(1000×1000 @ 30 m)"]
    py_ms = [bench["py_plan_mean_ms"], bench["py_full_radar_ms"]]
    cpp_ms = [bench["cpp_plan_mean_ms"], bench["cpp_full_radar_mean_ms"]]

    x = np.arange(len(cats))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, py_ms, width=w, color="#78909C", label="Python Reference")
    b2 = axes[0].bar(x + w / 2, cpp_ms, width=w, color="#00ACC1", label="C++17 Kernel (Single-Core)")
    axes[0].axhline(50.0, color="#D32F2F", ls="--", lw=1.5, label="50 ms Target")
    axes[0].set_yscale("log")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f} ms", ha="center", va="bottom", fontsize=8.3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylabel("Single-Site Latency (ms, log scale)")
    axes[0].set_title(f"C++17 Radial DP Speedup ({bench['full_speedup_x']:.1f}× on 1000×1000)")
    axes[0].grid(axis="y", alpha=0.25, which="both")
    axes[0].legend(loc="upper left")

    if abs_diffs.size > 0:
        nz = abs_diffs[abs_diffs > 0]
        if nz.size > 0:
            axes[1].hist(np.log10(np.maximum(nz, 1e-10)), bins=30, color="#26A69A", edgecolor="#004D40")
            axes[1].set_xlabel("log10(|P_d(Python) − P_d(C++17)|)")
        else:
            axes[1].text(0.5, 0.5, "Exact 0.0 difference across all cells!", ha="center", va="center", transform=axes[1].transAxes, fontsize=11, fontweight="bold")
        axes[1].axvline(np.log10(1e-4), color="#D32F2F", ls="--", lw=1.5, label="1e-4 Tolerance")
        axes[1].set_ylabel("Non-Zero Cell Count")
        axes[1].set_title(
            f"Parity Check (max diff = {bench['radar_parity_max_abs_diff']:.2e}, cov diff = {bench['radar_parity_coverage_diff']:.2e})"
        )
        axes[1].grid(alpha=0.25)
        axes[1].legend(loc="upper left")

    fig.savefig(out_path)
    plt.close(fig)


def fig15_radar_snr_and_terrain_slope(
    tiles: dict[str, TerrainTile],
    netra_sites: dict[str, list[SensorSite]],
    atms: dict[str, AtmosphereState],
    radar_params: RadarParams,
    out_path: Path,
) -> None:
    names = list(tiles.keys())
    fig, axes = plt.subplots(2, len(names), figsize=(6.2 * len(names), 8.4))
    if len(names) == 1:
        axes = axes[:, None]
    for col, name in enumerate(names):
        tile = tiles[name]
        ext = _extent_km(tile)
        slope = compute_slope_deg(tile.elevation_m, tile.resolution_m)

        ax0 = axes[0, col]
        im0 = ax0.imshow(slope, cmap="inferno", vmin=0.0, vmax=45.0, extent=ext)
        _plot_sites(ax0, netra_sites[name], tile.resolution_m, label_once=(col == len(names) - 1))
        ax0.set_title(f"{tile.label} — Terrain Slope (deg)\n[max={slope.max():.1f}°, mean={slope.mean():.1f}°]")
        ax0.set_xlabel("East (km)")
        ax0.set_ylabel("South (km)")
        if col == len(names) - 1:
            ax0.legend(loc="lower right", framealpha=0.85)
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03, label="deg")

        # Best SNR margin across radar sites
        radar_sites = [s for s in netra_sites[name] if s.kind == "radar"]
        snr_max = np.full(tile.shape, -60.0, dtype=np.float32)
        for rs in radar_sites:
            _pd, snr = evaluate_radar_site(tile, rs, atms[name], radar_params, return_snr=True)
            snr_max = np.maximum(snr_max, snr)

        ax1 = axes[1, col]
        im1 = ax1.imshow(np.clip(snr_max, -20.0, 45.0), cmap="turbo", vmin=-20.0, vmax=45.0, extent=ext)
        _plot_sites(ax1, radar_sites, tile.resolution_m)
        ax1.set_title(f"{tile.label} — Best Radar SNR Margin (dB)\n[{atms[name].label}]")
        ax1.set_xlabel("East (km)")
        ax1.set_ylabel("South (km)")
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, label="SNR (dB)")

    fig.subplots_adjust(hspace=0.42, wspace=0.28)
    fig.suptitle("Terrain Slope Steepness & Peak Radar SNR Margin (4/3-Earth)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.savefig(out_path)
    plt.close(fig)


def fig16_atmosphere_and_glare_physics(
    eoir_params: EOIRParams,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel 1: ITU-R P.838 specific rain attenuation vs rain rate
    rain = np.linspace(0.0, 50.0, 120)
    for freq, lbl, col in (
        (3.0, "S-band (3.0 GHz)", "#1565C0"),
        (5.5, "C-band (5.5 GHz)", "#00897B"),
        (9.4, "X-band (9.4 GHz, NETRA)", "#E65100"),
        (14.0, "Ku-band (14.0 GHz)", "#6A1B9A"),
    ):
        vals = [itu_p838_rain_attenuation_db_per_km(freq, float(r)) for r in rain]
        lw = 2.4 if freq == 9.4 else 1.6
        axes[0].plot(rain, vals, color=col, lw=lw, label=lbl)
    axes[0].axvline(22.0, color="#B71C1C", ls=":", lw=1.2, label="Monsoon (22 mm/hr)")
    axes[0].set_xlabel("Rain Rate (mm/hr)")
    axes[0].set_ylabel("Specific Attenuation γ_R (dB/km)")
    axes[0].set_title("ITU-R P.838 Rain Attenuation")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.8)

    # Panel 2: Koschmieder Visible EO vs LWIR Thermal transmittance vs range
    d_km = np.linspace(0.0, 16.0, 150)
    for vis, cloud, lbl, col, ls in (
        (25.0, 0.08, "LWIR Clear P50 (V=25 km)", "#0277BD", "-"),
        (9.5, 0.30, "LWIR Winter P90 (V=9.5 km)", "#00897B", "-"),
        (3.5, 0.68, "LWIR Monsoon P90 (V=3.5 km)", "#C62828", "-"),
        (3.5, 0.68, "Visible Monsoon P90 (ref)", "#880E4F", "--"),
    ):
        beta_v = koschmieder_extinction_per_km(vis, eoir_params.contrast_threshold)
        if "Visible" in lbl:
            pd_curve = eoir_params.p_detect_clear_max * np.exp(-beta_v * d_km) * (1.0 - cloud)
        else:
            beta_eff = beta_v * eoir_params.lwir_extinction_scale
            wf = 1.0 - eoir_params.cloud_obscuration_weight * cloud
            pd_curve = eoir_params.p_detect_clear_max * np.exp(-beta_eff * d_km) * wf
        axes[1].plot(d_km, pd_curve, color=col, lw=2.0, ls=ls, label=lbl)
    axes[1].axhline(0.50, color="#546E7A", ls=":", lw=1.0)
    axes[1].set_xlabel("Slant Range (km)")
    axes[1].set_ylabel("EO-IR Unobstructed P_d")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("LWIR Thermal vs Visible Extinction")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.8)

    # Panel 3: Solar glare azimuthal multiplier (polar plot style via linear wrap)
    az = np.linspace(0.0, 360.0, 361, dtype=np.float32)
    mult = solar_glare_multiplier(
        az,
        solar_azimuth_deg=eoir_params.solar_azimuth_deg,
        solar_elevation_deg=eoir_params.solar_elevation_deg,
        glare_half_angle_deg=eoir_params.glare_half_angle_deg,
        glare_penalty=eoir_params.glare_penalty,
    )
    axes[2].plot(az, mult, color="#F57C00", lw=2.2)
    axes[2].fill_between(az, mult, 1.0, color="#FFB300", alpha=0.28, label="Glare Penalty Sector")
    axes[2].axvline(eoir_params.solar_azimuth_deg, color="#BF360C", ls="--", lw=1.3, label=f"Sun Az ({eoir_params.solar_azimuth_deg:.0f}°)")
    axes[2].set_xlabel("Sensor Look Bearing (° CW from North)")
    axes[2].set_ylabel("EO Detection Multiplier")
    axes[2].set_xlim(0, 360)
    axes[2].set_ylim(0.55, 1.05)
    axes[2].set_title("Daytime EO Solar Glare Attenuation")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7.8)

    fig.suptitle("NETRA Forward Atmospheric & Electro-Optical Physics Priors", fontsize=12.5, fontweight="bold", y=1.04)
    fig.savefig(out_path)
    plt.close(fig)
