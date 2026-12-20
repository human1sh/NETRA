"""Monte Carlo DEM error (±σ_z) & seasonal weather uncertainty quantification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .atmosphere import AtmosphereState, sample_atmosphere_state
from .dem import TerrainTile
from .propagation import EOIRParams, RadarParams, SensorSite, evaluate_array


@dataclass
class MonteCarloSummary:
    """Summary statistics across Monte Carlo DEM + atmosphere realizations."""

    n_samples: int
    coverage_samples: np.ndarray
    blind_zone_samples: np.ndarray
    redundancy_samples: np.ndarray
    diversity_samples: np.ndarray
    coverage_mean: float
    coverage_std: float
    coverage_p10: float
    coverage_p50: float
    coverage_p90: float
    blind_zone_mean: float
    redundancy_mean: float
    diversity_mean: float

    def to_dict(self) -> dict[str, float]:
        return {
            "n_samples": float(self.n_samples),
            "coverage_mean": self.coverage_mean,
            "coverage_std": self.coverage_std,
            "coverage_p10": self.coverage_p10,
            "coverage_p50": self.coverage_p50,
            "coverage_p90": self.coverage_p90,
            "blind_zone_mean": self.blind_zone_mean,
            "redundancy_mean": self.redundancy_mean,
            "diversity_mean": self.diversity_mean,
        }


def run_monte_carlo_uncertainty(
    tile: TerrainTile,
    sites: list[SensorSite],
    base_atm: AtmosphereState,
    radar_params: RadarParams,
    eoir_params: EOIRParams,
    n_samples: int = 40,
    dem_sigma_z_m: float = 6.5,
    weather_jitter_frac: float = 0.15,
    coverage_threshold: float = 0.80,
    seed: int = 42,
) -> MonteCarloSummary:
    """Evaluate fixed sensor array under DEM ±σ_z and seasonal weather uncertainty."""
    rng = np.random.default_rng(seed)
    covs = np.empty(n_samples, dtype=np.float64)
    blinds = np.empty(n_samples, dtype=np.float64)
    reds = np.empty(n_samples, dtype=np.float64)
    divs = np.empty(n_samples, dtype=np.float64)

    for i in range(n_samples):
        # Perturb DEM elevation with uncorrelated Gaussian vertical RMSE σ_z
        noisy_elev = (
            tile.elevation_m.astype(np.float64)
            + rng.normal(0.0, dem_sigma_z_m, size=tile.shape)
        ).astype(np.float32)
        noisy_tile = TerrainTile(
            aoi_name=tile.aoi_name,
            label=tile.label,
            regime=tile.regime,
            elevation_m=noisy_elev,
            clutter_db=tile.clutter_db,
            landcover_code=tile.landcover_code,
            priority_mask=tile.priority_mask,
            resolution_m=tile.resolution_m,
            source=tile.source,
            lat_center=tile.lat_center,
            lon_center=tile.lon_center,
        )
        atm_i = sample_atmosphere_state(base_atm, rng, jitter_frac=weather_jitter_frac)
        ev = evaluate_array(
            noisy_tile,
            sites,
            atm_i,
            radar_params,
            eoir_params,
            coverage_threshold=coverage_threshold,
        )
        covs[i] = ev.coverage_frac
        blinds[i] = ev.blind_zone_frac
        reds[i] = ev.redundancy_frac
        divs[i] = ev.diversity_frac

    return MonteCarloSummary(
        n_samples=n_samples,
        coverage_samples=covs,
        blind_zone_samples=blinds,
        redundancy_samples=reds,
        diversity_samples=divs,
        coverage_mean=float(np.mean(covs)),
        coverage_std=float(np.std(covs)),
        coverage_p10=float(np.percentile(covs, 10)),
        coverage_p50=float(np.percentile(covs, 50)),
        coverage_p90=float(np.percentile(covs, 90)),
        blind_zone_mean=float(np.mean(blinds)),
        redundancy_mean=float(np.mean(reds)),
        diversity_mean=float(np.mean(divs)),
    )
