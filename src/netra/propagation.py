"""Forward sensor-physics propagation: 4/3-Earth radar LOS/SNR and EO-IR viewshed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .atmosphere import (
    AtmosphereState,
    itu_p838_rain_attenuation_db_per_km,
    koschmieder_extinction_per_km,
    solar_glare_multiplier,
)
from .dem import TerrainTile

R_EARTH_M = 6_371_000.0
SPEED_OF_LIGHT_MPS = 299_792_458.0


@dataclass(frozen=True)
class SensorSite:
    """Single sensor placement on a grid."""

    row: int
    col: int
    kind: str  # "radar" or "eoir"


@dataclass(frozen=True)
class RadarParams:
    mast_height_m: float = 25.0
    target_height_m: float = 30.0
    max_range_m: float = 24_000.0
    frequency_ghz: float = 9.4
    ref_range_m: float = 18_000.0
    snr_ref_db: float = 12.0
    snr_detect_50_db: float = 6.0
    snr_slope_db: float = 2.2
    min_grazing_deg: float = 0.15
    fresnel_clearance_frac: float = 0.60
    refraction_k: float = 4.0 / 3.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> RadarParams:
        return cls(
            mast_height_m=float(cfg["mast_height_m"]),
            target_height_m=float(cfg["target_height_m"]),
            max_range_m=float(cfg["max_range_m"]),
            frequency_ghz=float(cfg["frequency_ghz"]),
            ref_range_m=float(cfg["ref_range_m"]),
            snr_ref_db=float(cfg["snr_ref_db"]),
            snr_detect_50_db=float(cfg["snr_detect_50_db"]),
            snr_slope_db=float(cfg["snr_slope_db"]),
            min_grazing_deg=float(cfg["min_grazing_deg"]),
            fresnel_clearance_frac=float(cfg["fresnel_clearance_frac"]),
            refraction_k=float(cfg["refraction_k"]),
        )


@dataclass(frozen=True)
class EOIRParams:
    mast_height_m: float = 18.0
    target_height_m: float = 15.0
    max_range_m: float = 14_000.0
    contrast_threshold: float = 0.05
    lwir_extinction_scale: float = 0.40
    cloud_obscuration_weight: float = 0.50
    solar_azimuth_deg: float = 135.0
    solar_elevation_deg: float = 28.0
    glare_half_angle_deg: float = 22.0
    glare_penalty: float = 0.35
    p_detect_clear_max: float = 0.96

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> EOIRParams:
        return cls(
            mast_height_m=float(cfg["mast_height_m"]),
            target_height_m=float(cfg["target_height_m"]),
            max_range_m=float(cfg["max_range_m"]),
            contrast_threshold=float(cfg["contrast_threshold"]),
            lwir_extinction_scale=float(cfg.get("lwir_extinction_scale", 0.40)),
            cloud_obscuration_weight=float(cfg.get("cloud_obscuration_weight", 0.50)),
            solar_azimuth_deg=float(cfg["solar_azimuth_deg"]),
            solar_elevation_deg=float(cfg["solar_elevation_deg"]),
            glare_half_angle_deg=float(cfg["glare_half_angle_deg"]),
            glare_penalty=float(cfg["glare_penalty"]),
            p_detect_clear_max=float(cfg["p_detect_clear_max"]),
        )


@dataclass
class ArrayEvaluation:
    """Joint multi-sensor evaluation outputs."""

    p_joint: np.ndarray            # float32 (H, W)
    p_radar: np.ndarray            # float32 (H, W)
    p_eoir: np.ndarray             # float32 (H, W)
    coverage_count: np.ndarray     # uint8   (H, W) sensors with P_d >= 0.50
    radar_count: np.ndarray        # uint8   (H, W)
    eoir_count: np.ndarray         # uint8   (H, W)
    per_site_pd: list[np.ndarray]  # list of (H, W) float32
    coverage_frac: float
    blind_zone_frac: float
    redundancy_frac: float
    diversity_frac: float
    mean_p_joint: float


def compute_radial_horizon_dp(
    elevation_m: np.ndarray,
    sr: int,
    sc: int,
    resolution_m: float,
    max_range_m: float,
    mast_height_m: float,
    target_height_m: float,
    refraction_k: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(R^2) exact octant radial horizon-slope DP viewshed.

    Returns:
      los_clear: bool (H, W) — True where target has unobstructed LOS above terrain
      max_obs_slope: float32 (H, W) — maximum terrain elevation slope (dz/d) from sensor
      dist_m: float32 (H, W) — horizontal distance from sensor (m)
    """
    h, w = elevation_m.shape
    elev = elevation_m.astype(np.float64, copy=False)
    z_s = float(elev[sr, sc]) + mast_height_m
    r_eff = refraction_k * R_EARTH_M
    inv_2reff = 1.0 / (2.0 * r_eff)
    max_r_cells = int(np.ceil(max_range_m / resolution_m))

    # Work in bounding box around sensor
    r0 = max(0, sr - max_r_cells)
    r1 = min(h, sr + max_r_cells + 1)
    c0 = max(0, sc - max_r_cells)
    c1 = min(w, sc + max_r_cells + 1)
    bh, bw = r1 - r0, c1 - c0
    lsr, lsc = sr - r0, sc - c0

    # Local horizon slope grid (max terrain slope seen strictly BEFORE reaching cell)
    # Initialized to -inf so sensor neighbors see unobstructed horizon
    hor_slope = np.full((bh, bw), -1e9, dtype=np.float64)
    own_slope = np.full((bh, bw), -1e9, dtype=np.float64)
    hor_slope[lsr, lsc] = -1e9
    own_slope[lsr, lsc] = -1e9

    local_elev = elev[r0:r1, c0:c1]

    # Sweep in 8 octants using Chebyshev ring step u = 1..max_r_cells
    # (du, dv) maps major axis u and minor axis v in [0..u]
    octants = [
        (1, 0, 0, 1),    # +r, +c (r-major)
        (1, 0, 0, -1),   # +r, -c
        (-1, 0, 0, 1),   # -r, +c
        (-1, 0, 0, -1),  # -r, -c
        (0, 1, 1, 0),    # +c, +r (c-major)
        (0, 1, -1, 0),   # +c, -r
        (0, -1, 1, 0),   # -c, +r
        (0, -1, -1, 0),  # -c, -r
    ]

    for dr_u, dc_u, dr_v, dc_v in octants:
        for u in range(1, max_r_cells + 1):
            # Vectorize across v = 0..u
            v = np.arange(0, u + 1, dtype=np.int64)
            rr = lsr + dr_u * u + dr_v * v
            cc = lsc + dc_u * u + dc_v * v
            in_b = (rr >= 0) & (rr < bh) & (cc >= 0) & (cc < bw)
            if not np.any(in_b):
                continue
            rr = rr[in_b]
            cc = cc[in_b]
            vv = v[in_b].astype(np.float64)

            d_u = float(u) * resolution_m
            d_v = vv * resolution_m
            d = np.hypot(d_u, d_v)
            in_r = d <= max_range_m + resolution_m
            if not np.any(in_r):
                continue
            rr = rr[in_r]
            cc = cc[in_r]
            vv = vv[in_r]
            d = d[in_r]

            # Parent interpolation along ray back to sensor:
            # At step u-1, ray passes at minor coord vp = vv * (u-1) / u
            if u == 1:
                parent_hor = np.full(rr.shape, -1e9, dtype=np.float64)
            else:
                vp = vv * (float(u - 1) / float(u))
                v_lo = np.floor(vp).astype(np.int64)
                v_hi = np.minimum(v_lo + 1, u - 1)
                frac = vp - v_lo.astype(np.float64)

                pr_lo = lsr + dr_u * (u - 1) + dr_v * v_lo
                pc_lo = lsc + dc_u * (u - 1) + dc_v * v_lo
                pr_hi = lsr + dr_u * (u - 1) + dr_v * v_hi
                pc_hi = lsc + dc_u * (u - 1) + dc_v * v_hi

                # Clamp parent coords just in case
                pr_lo = np.clip(pr_lo, 0, bh - 1)
                pc_lo = np.clip(pc_lo, 0, bw - 1)
                pr_hi = np.clip(pr_hi, 0, bh - 1)
                pc_hi = np.clip(pc_hi, 0, bw - 1)

                s_lo = np.maximum(hor_slope[pr_lo, pc_lo], own_slope[pr_lo, pc_lo])
                s_hi = np.maximum(hor_slope[pr_hi, pc_hi], own_slope[pr_hi, pc_hi])
                parent_hor = (1.0 - frac) * s_lo + frac * s_hi

            # Terrain elevation slope (curvature-corrected) at this cell
            z_g = local_elev[rr, cc] - (d * d) * inv_2reff
            s_g = (z_g - z_s) / d

            hor_slope[rr, cc] = parent_hor
            own_slope[rr, cc] = s_g

    # Build full output arrays
    los_clear = np.zeros((h, w), dtype=bool)
    max_obs = np.full((h, w), -1e9, dtype=np.float32)
    dist_full = np.full((h, w), np.inf, dtype=np.float32)

    gy, gx = np.indices((bh, bw), dtype=np.float64)
    dy = (gy - float(lsr)) * resolution_m
    dx = (gx - float(lsc)) * resolution_m
    d_local = np.hypot(dx, dy)
    within = d_local <= max_range_m

    z_target = local_elev + target_height_m - (d_local * d_local) * inv_2reff
    with np.errstate(divide="ignore", invalid="ignore"):
        s_target = np.where(d_local > 0.0, (z_target - z_s) / np.maximum(d_local, 1e-9), 1e9)

    clear_local = within & ((d_local == 0.0) | (s_target >= hor_slope))
    los_clear[r0:r1, c0:c1] = clear_local
    max_obs[r0:r1, c0:c1] = np.where(within, hor_slope, -1e9).astype(np.float32)
    dist_full[r0:r1, c0:c1] = np.where(within, d_local, np.inf).astype(np.float32)
    return los_clear, max_obs, dist_full


def evaluate_radar_site(
    tile: TerrainTile,
    site: SensorSite,
    atm: AtmosphereState,
    params: RadarParams,
    return_snr: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate a single radar site's P_d(x, y) map (and optionally SNR margin in dB)."""
    los_clear, max_obs, dist_m = compute_radial_horizon_dp(
        elevation_m=tile.elevation_m,
        sr=site.row,
        sc=site.col,
        resolution_m=tile.resolution_m,
        max_range_m=params.max_range_m,
        mast_height_m=params.mast_height_m,
        target_height_m=params.target_height_m,
        refraction_k=params.refraction_k,
    )

    h, w = tile.shape
    pd = np.zeros((h, w), dtype=np.float32)
    snr_out = np.full((h, w), -60.0, dtype=np.float32)

    valid = los_clear & (dist_m <= params.max_range_m)
    if not np.any(valid):
        return (pd, snr_out) if return_snr else pd

    d = np.maximum(dist_m[valid].astype(np.float64), tile.resolution_m)
    d_km = d / 1000.0

    # Target slope above sensor tangent plane
    r_eff = params.refraction_k * R_EARTH_M
    z_s = float(tile.elevation_m[site.row, site.col]) + params.mast_height_m
    z_t = tile.elevation_m[valid].astype(np.float64) + params.target_height_m - (d * d) / (2.0 * r_eff)
    s_t = (z_t - z_s) / d
    obs = max_obs[valid].astype(np.float64)
    # Handle sensor cell & immediate neighbors with -1e9 horizon
    obs_eff = np.where(obs < -1e6, s_t - 0.1, obs)
    margin_slope = np.maximum(s_t - obs_eff, 0.0)
    grazing_deg = np.degrees(np.arctan(margin_slope))

    # Free-space R^-4 SNR budget
    snr_fs = params.snr_ref_db + 40.0 * np.log10(params.ref_range_m / d)
    # Two-way rain attenuation (ITU-R P.838)
    gamma_r = itu_p838_rain_attenuation_db_per_km(params.frequency_ghz, atm.rain_rate_mm_hr)
    loss_rain = 2.0 * gamma_r * d_km
    # Surface clutter penalty (WorldCover)
    loss_clutter = tile.clutter_db[valid].astype(np.float64)
    # Grazing-angle & Fresnel proxy penalty for low-clearance near-horizon beams
    loss_grazing = np.where(grazing_deg < params.min_grazing_deg, 4.0, 0.0)
    wavelength_m = SPEED_OF_LIGHT_MPS / (params.frequency_ghz * 1e9)
    r_f1_mid = np.sqrt(wavelength_m * d * 0.25)
    # Excess clearance above grazing line approximated at mid-path
    approx_clearance = np.tan(np.radians(grazing_deg)) * (0.5 * d)
    fresnel_frac = approx_clearance / np.maximum(r_f1_mid, 1e-3)
    loss_fresnel = np.where(
        fresnel_frac < params.fresnel_clearance_frac,
        6.0 * (1.0 - np.clip(fresnel_frac / params.fresnel_clearance_frac, 0.0, 1.0)),
        0.0,
    )

    snr_db = snr_fs - loss_rain - loss_clutter - loss_grazing - loss_fresnel
    # Logistic detection curve
    z_logit = np.clip((snr_db - params.snr_detect_50_db) / params.snr_slope_db, -40.0, 40.0)
    pd_val = 1.0 / (1.0 + np.exp(-z_logit))
    # Ensure sensor cell itself has high probability
    pd_val = np.where(dist_m[valid] == 0.0, 0.995, pd_val)

    pd[valid] = pd_val.astype(np.float32)
    snr_out[valid] = snr_db.astype(np.float32)
    return (pd, snr_out) if return_snr else pd


def evaluate_eoir_site(
    tile: TerrainTile,
    site: SensorSite,
    atm: AtmosphereState,
    params: EOIRParams,
) -> np.ndarray:
    """Evaluate a single EO-IR sensor's P_d(x, y) map."""
    los_clear, _max_obs, dist_m = compute_radial_horizon_dp(
        elevation_m=tile.elevation_m,
        sr=site.row,
        sc=site.col,
        resolution_m=tile.resolution_m,
        max_range_m=params.max_range_m,
        mast_height_m=params.mast_height_m,
        target_height_m=params.target_height_m,
        refraction_k=1.0,  # Straight-line geometric optical LOS
    )

    h, w = tile.shape
    pd = np.zeros((h, w), dtype=np.float32)
    valid = los_clear & (dist_m <= params.max_range_m)
    if not np.any(valid):
        return pd

    rr, cc = np.nonzero(valid)
    d_km = dist_m[valid].astype(np.float64) / 1000.0
    beta_vis = koschmieder_extinction_per_km(atm.visibility_km, params.contrast_threshold)
    beta_eff = beta_vis * params.lwir_extinction_scale
    t_atm = np.exp(-beta_eff * d_km)
    weather_factor = 1.0 - params.cloud_obscuration_weight * atm.cloud_fog_prob

    # Azimuth clockwise from North: dx east (+col), -dy north (-row)
    dy_north = -(rr.astype(np.float64) - float(site.row))
    dx_east = cc.astype(np.float64) - float(site.col)
    bearing_deg = np.degrees(np.arctan2(dx_east, dy_north)) % 360.0
    glare = solar_glare_multiplier(
        bearing_deg=bearing_deg,
        solar_azimuth_deg=params.solar_azimuth_deg,
        solar_elevation_deg=params.solar_elevation_deg,
        glare_half_angle_deg=params.glare_half_angle_deg,
        glare_penalty=params.glare_penalty,
    )
    # No glare at sensor cell itself
    glare = np.where(dist_m[valid] == 0.0, 1.0, glare)

    pd_val = params.p_detect_clear_max * t_atm * weather_factor * glare
    pd_val = np.where(dist_m[valid] == 0.0, params.p_detect_clear_max * weather_factor, pd_val)
    pd[valid] = np.clip(pd_val, 0.0, 1.0).astype(np.float32)
    return pd


def combine_site_probabilities(
    site_pds: list[np.ndarray],
    site_kinds: list[str],
    priority_mask: np.ndarray,
    coverage_threshold: float = 0.80,
) -> ArrayEvaluation:
    """Combine individual P_d maps into joint multi-sensor coverage metrics."""
    if not site_pds:
        raise ValueError("Need at least one sensor P_d map.")

    shape = site_pds[0].shape
    q_joint = np.ones(shape, dtype=np.float64)
    q_radar = np.ones(shape, dtype=np.float64)
    q_eoir = np.ones(shape, dtype=np.float64)
    cov_count = np.zeros(shape, dtype=np.uint8)
    rad_count = np.zeros(shape, dtype=np.uint8)
    eoir_count = np.zeros(shape, dtype=np.uint8)

    for pd, kind in zip(site_pds, site_kinds, strict=True):
        p = np.clip(pd.astype(np.float64), 0.0, 1.0)
        q_joint *= 1.0 - p
        is_hit = p >= 0.50
        cov_count += is_hit.astype(np.uint8)
        if kind == "radar":
            q_radar *= 1.0 - p
            rad_count += is_hit.astype(np.uint8)
        else:
            q_eoir *= 1.0 - p
            eoir_count += is_hit.astype(np.uint8)

    p_joint = (1.0 - q_joint).astype(np.float32)
    p_radar = (1.0 - q_radar).astype(np.float32)
    p_eoir = (1.0 - q_eoir).astype(np.float32)

    pm = priority_mask
    n_pm = max(int(np.count_nonzero(pm)), 1)
    covered = p_joint[pm] >= coverage_threshold
    coverage_frac = float(np.count_nonzero(covered) / n_pm)
    blind_zone_frac = 1.0 - coverage_frac
    redundancy_frac = float(np.count_nonzero(cov_count[pm] >= 2) / n_pm)
    diversity_frac = float(np.count_nonzero((rad_count[pm] >= 1) & (eoir_count[pm] >= 1)) / n_pm)
    mean_p_joint = float(np.mean(p_joint[pm]))

    return ArrayEvaluation(
        p_joint=p_joint,
        p_radar=p_radar,
        p_eoir=p_eoir,
        coverage_count=cov_count,
        radar_count=rad_count,
        eoir_count=eoir_count,
        per_site_pd=site_pds,
        coverage_frac=coverage_frac,
        blind_zone_frac=blind_zone_frac,
        redundancy_frac=redundancy_frac,
        diversity_frac=diversity_frac,
        mean_p_joint=mean_p_joint,
    )


def evaluate_array(
    tile: TerrainTile,
    sites: list[SensorSite],
    atm: AtmosphereState,
    radar_params: RadarParams,
    eoir_params: EOIRParams,
    coverage_threshold: float = 0.80,
) -> ArrayEvaluation:
    """Evaluate a complete multi-sensor placement from scratch."""
    pds: list[np.ndarray] = []
    kinds: list[str] = []
    for s in sites:
        if s.kind == "radar":
            pd = evaluate_radar_site(tile, s, atm, radar_params)
        elif s.kind == "eoir":
            pd = evaluate_eoir_site(tile, s, atm, eoir_params)
        else:
            raise ValueError(f"Unknown sensor kind: {s.kind}")
        pds.append(pd)
        kinds.append(s.kind)
    return combine_site_probabilities(pds, kinds, tile.priority_mask, coverage_threshold)


def compute_radial_profile(
    tile: TerrainTile,
    sr: int,
    sc: int,
    tr: int,
    tc: int,
    mast_height_m: float,
    target_height_m: float,
    refraction_k: float = 4.0 / 3.0,
    n_samples: int = 240,
) -> dict[str, np.ndarray]:
    """Compute a 1D terrain cross-section & LOS horizon ray for plotting dead zones."""
    total_d = float(np.hypot((tr - sr) * tile.resolution_m, (tc - sc) * tile.resolution_m))
    dists = np.linspace(0.0, total_d, n_samples)
    fracs = dists / max(total_d, 1e-6)
    rr = np.clip(np.round(sr + fracs * (tr - sr)).astype(int), 0, tile.shape[0] - 1)
    cc = np.clip(np.round(sc + fracs * (tc - sc)).astype(int), 0, tile.shape[1] - 1)
    r_eff = refraction_k * R_EARTH_M
    terr = tile.elevation_m[rr, cc].astype(np.float64) - (dists**2) / (2.0 * r_eff)
    z_s = float(tile.elevation_m[sr, sc]) + mast_height_m

    # Running horizon line from sensor
    max_slope = np.full(n_samples, -1e9, dtype=np.float64)
    horizon_z = np.empty(n_samples, dtype=np.float64)
    horizon_z[0] = z_s
    cur_max = -1e9
    for i in range(1, n_samples):
        s_i = (terr[i] - z_s) / dists[i]
        max_slope[i] = cur_max
        horizon_z[i] = z_s + cur_max * dists[i] if cur_max > -1e6 else terr[i]
        if s_i > cur_max:
            cur_max = s_i

    target_z = terr + target_height_m
    visible = np.ones(n_samples, dtype=bool)
    visible[1:] = target_z[1:] >= horizon_z[1:]
    return {
        "dist_km": dists / 1000.0,
        "terrain_m": terr,
        "horizon_m": horizon_z,
        "target_m": target_z,
        "visible": visible,
    }
