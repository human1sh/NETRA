"""Atmospheric propagation priors: ITU-R P.838 rain, Koschmieder visibility, solar glare."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# ITU-R P.838-3 horizontal/mean polarization approximate coefficients (k, alpha)
_ITU_P838_TABLE: list[tuple[float, float, float]] = [
    (3.0, 0.00041, 0.980),
    (5.5, 0.00180, 1.150),
    (9.4, 0.00960, 1.240),   # Generic X-band
    (14.0, 0.03200, 1.170),
    (20.0, 0.07500, 1.090),
    (35.0, 0.28000, 0.960),
]


@dataclass(frozen=True)
class AtmosphereState:
    """Seasonal atmospheric conditions driving radar & EO-IR degradation."""

    name: str
    label: str
    rain_rate_mm_hr: float
    visibility_km: float
    cloud_fog_prob: float
    humidity_pct: float


def load_atmosphere_state(name: str, atm_cfg: dict[str, Any]) -> AtmosphereState:
    """Build an AtmosphereState from config.yaml."""
    seasons = atm_cfg["seasons"]
    if name not in seasons:
        raise KeyError(f"Unknown season '{name}'. Available: {list(seasons.keys())}")
    s = seasons[name]
    return AtmosphereState(
        name=name,
        label=str(s.get("label", name)),
        rain_rate_mm_hr=float(s["rain_rate_mm_hr"]),
        visibility_km=float(s["visibility_km"]),
        cloud_fog_prob=float(s["cloud_fog_prob"]),
        humidity_pct=float(s["humidity_pct"]),
    )


def itu_p838_rain_attenuation_db_per_km(frequency_ghz: float, rain_rate_mm_hr: float) -> float:
    """Compute specific rain attenuation gamma_R = k * R^alpha (dB/km).

    Uses log-linear interpolation of ITU-R P.838 mean-polarization coefficients.
    """
    r = max(float(rain_rate_mm_hr), 0.0)
    if r == 0.0:
        return 0.0

    freqs = np.array([row[0] for row in _ITU_P838_TABLE], dtype=np.float64)
    ks = np.array([row[1] for row in _ITU_P838_TABLE], dtype=np.float64)
    alphas = np.array([row[2] for row in _ITU_P838_TABLE], dtype=np.float64)

    f = float(np.clip(frequency_ghz, freqs[0], freqs[-1]))
    log_k = float(np.interp(np.log10(f), np.log10(freqs), np.log10(ks)))
    k = 10.0**log_k
    alpha = float(np.interp(np.log10(f), np.log10(freqs), alphas))
    return float(k * (r**alpha))


def koschmieder_extinction_per_km(visibility_km: float, contrast_threshold: float = 0.05) -> float:
    """Compute Koschmieder atmospheric extinction coefficient beta (km^-1).

    From C = exp(-beta * V)  =>  beta = -ln(C) / V.
    For standard C = 0.05, beta ≈ 2.9957 / V.
    """
    v = max(float(visibility_km), 0.05)
    c = float(np.clip(contrast_threshold, 1e-4, 0.99))
    return float(-np.log(c) / v)


def solar_glare_multiplier(
    bearing_deg: np.ndarray,
    solar_azimuth_deg: float,
    solar_elevation_deg: float,
    glare_half_angle_deg: float = 22.0,
    glare_penalty: float = 0.35,
) -> np.ndarray:
    """Return multiplicative EO detection factor [1 - penalty, 1.0] for solar glare sector.

    bearing_deg: azimuth from sensor toward target cell, degrees clockwise from North.
    Glare applies only when the sun is above the horizon and below ~55 deg elevation.
    """
    if solar_elevation_deg <= 0.0 or solar_elevation_deg > 55.0:
        return np.ones_like(bearing_deg, dtype=np.float32)

    diff = np.abs((bearing_deg - solar_azimuth_deg + 180.0) % 360.0 - 180.0)
    # Smooth cosine taper inside the glare cone
    in_cone = diff < glare_half_angle_deg
    mult = np.ones_like(bearing_deg, dtype=np.float32)
    if np.any(in_cone):
        t = diff[in_cone] / max(glare_half_angle_deg, 1e-6)
        taper = 0.5 * (1.0 + np.cos(np.pi * t))
        mult[in_cone] = 1.0 - float(glare_penalty) * taper
    return mult


def sample_atmosphere_state(
    base: AtmosphereState,
    rng: np.random.Generator,
    jitter_frac: float = 0.15,
) -> AtmosphereState:
    """Draw a perturbed AtmosphereState for Monte Carlo seasonal envelopes."""
    rain = max(0.0, base.rain_rate_mm_hr * (1.0 + rng.normal(0.0, jitter_frac)))
    vis = max(0.5, base.visibility_km * (1.0 + rng.normal(0.0, jitter_frac)))
    cloud = float(np.clip(base.cloud_fog_prob + rng.normal(0.0, 0.08), 0.0, 0.98))
    hum = float(np.clip(base.humidity_pct + rng.normal(0.0, 5.0), 5.0, 100.0))
    return AtmosphereState(
        name=base.name,
        label=base.label,
        rain_rate_mm_hr=rain,
        visibility_km=vis,
        cloud_fog_prob=cloud,
        humidity_pct=hum,
    )
