"""Terrain DEM loading: ISRO Cartosat-1 CartoDEM 30 m with elevation-derived land cover fallback (+ synthetic unit-test fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

# ESA WorldCover simplified class codes used for surface clutter priors (dB penalty)
WORLDCOVER_CLUTTER_DB = {
    10: 5.5,  # Tree cover / dense forest
    20: 3.0,  # Shrubland
    30: 1.5,  # Grassland
    40: 1.2,  # Cropland
    50: 4.5,  # Built-up / urban clutter
    60: 0.5,  # Bare / sparse vegetation / scree
    70: 0.3,  # Snow and ice
    80: 0.0,  # Permanent water bodies
    90: 1.8,  # Herbaceous wetland
}

def load_cartodem_tif(
    aoi_name: str,
    lat_center: float,
    lon_center: float,
    size_m: float,
    target_shape: tuple[int, int],
    cartodem_dir: Path,
) -> np.ndarray | None:
    """Load and crop a local ISRO Cartosat-1 CartoDEM 30 m GeoTIFF (from Bhoonidhi)."""
    aoi_dir = cartodem_dir / aoi_name
    if not aoi_dir.exists():
        return None
    tifs = sorted(aoi_dir.rglob("*.tif"))
    # Prefer DEM product GeoTIFF over ancillary masks
    dem_tifs = [p for p in tifs if "dem" in p.name.lower()] or tifs
    if not dem_tifs:
        return None

    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.windows import from_bounds
    except ImportError:
        return None

    half_lat = (size_m / 2.0) / 111320.0
    half_lon = (size_m / 2.0) / (111320.0 * max(np.cos(np.radians(lat_center)), 0.1))

    with rasterio.open(dem_tifs[0]) as src:
        win = from_bounds(
            lon_center - half_lon,
            lat_center - half_lat,
            lon_center + half_lon,
            lat_center + half_lat,
            src.transform,
        )
        arr = src.read(
            1,
            window=win,
            out_shape=target_shape,
            resampling=Resampling.bilinear,
            boundless=True,
            fill_value=np.nan,
        ).astype(np.float32)
        nodata = src.nodata
        valid = np.isfinite(arr)
        if nodata is not None:
            valid &= arr != nodata
        if not np.any(valid):
            return None
        # Catch classic CartoDEM fill/stereo-void sentinels (< 0 m inland)
        valid &= arr > 0.0
        if not np.any(valid):
            return None
        arr[~valid] = float(np.nanmedian(arr[valid]))
        return arr


@dataclass
class TerrainTile:
    """Container for a co-registered DEM, clutter, and priority mask tile."""

    aoi_name: str
    label: str
    regime: str
    elevation_m: np.ndarray        # float32 (H, W)
    clutter_db: np.ndarray         # float32 (H, W) radar clutter penalty
    landcover_code: np.ndarray     # uint8   (H, W) simplified WorldCover code
    priority_mask: np.ndarray      # bool    (H, W) cells counted in coverage metric
    resolution_m: float
    source: str                    # "copernicus_glo30" or "synthetic_<regime>"
    lat_center: float
    lon_center: float

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.elevation_m.shape[0]), int(self.elevation_m.shape[1])

    @property
    def size_m(self) -> float:
        return float(self.elevation_m.shape[0]) * self.resolution_m


def compute_slope_deg(elevation_m: np.ndarray, resolution_m: float) -> np.ndarray:
    """Compute terrain slope in degrees using central differences."""
    dy, dx = np.gradient(elevation_m.astype(np.float64), resolution_m)
    grad = np.hypot(dx, dy)
    return np.degrees(np.arctan(grad)).astype(np.float32)


def _synth_ladakh_ridge(
    ny: int,
    nx: int,
    size_m: float,
    base_elev: float,
    relief: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a high-altitude steep ridge-and-valley terrain (Ladakh regime).

    Designed with sharp flanking crests and narrow incised valleys so naive
    highest-peak siting exhibits the classic dead-zone-below-crest shadow.
    """
    y = np.linspace(-1.0, 1.0, ny, dtype=np.float64)[:, None]
    x = np.linspace(-1.0, 1.0, nx, dtype=np.float64)[None, :]

    # Primary diagonal ridge spine + secondary parallel spurs
    spine = np.exp(-((0.68 * x + 0.73 * y - 0.05) / 0.24) ** 2)
    spur_ne = 0.82 * np.exp(-((x - 0.48) ** 2 / 0.09 + (y + 0.35) ** 2 / 0.22))
    spur_sw = 0.78 * np.exp(-((x + 0.52) ** 2 / 0.11 + (y - 0.38) ** 2 / 0.19))
    peak_w = 0.65 * np.exp(-((x + 0.18) ** 2 / 0.05 + (y + 0.56) ** 2 / 0.05))
    peak_e = 0.58 * np.exp(-((x - 0.62) ** 2 / 0.04 + (y - 0.45) ** 2 / 0.04))

    # Deep V-shaped valley cut crossing the central pass
    valley_dist = np.abs(0.73 * x - 0.68 * y + 0.12)
    valley_cut = 0.46 * np.exp(-(valley_dist / 0.16) ** 1.6)
    gorge_branch = 0.28 * np.exp(-((x + 0.25 * y + 0.15) / 0.11) ** 2)

    # Multi-scale isotropic ridges (ridged multifractal-like roughness)
    noise_c = gaussian_filter(rng.standard_normal((ny, nx)), sigma=max(2.0, ny / 18.0))
    noise_m = gaussian_filter(rng.standard_normal((ny, nx)), sigma=max(1.2, ny / 45.0))
    noise_f = gaussian_filter(rng.standard_normal((ny, nx)), sigma=max(0.8, ny / 110.0))

    def _norm(arr: np.ndarray) -> np.ndarray:
        std = float(np.std(arr))
        return arr / std if std > 1e-9 else np.zeros_like(arr)

    ridged = (
        0.16 * (1.0 - np.abs(_norm(noise_c)))
        + 0.08 * (1.0 - np.abs(_norm(noise_m)))
        + 0.03 * _norm(noise_f)
    )

    # Emphasize sharp crest shoulders (convex near peak, concave below)
    raw = 0.85 * spine + spur_ne + spur_sw + peak_w + peak_e - valley_cut - gorge_branch + ridged
    raw = raw - np.min(raw)
    raw = raw / max(float(np.max(raw)), 1e-9)
    # Power shaping sharpens peaks slightly and flattens deep valley floors
    elev = base_elev + relief * (raw**1.28)
    elev = elev.astype(np.float32)

    # Land cover: snow on highest crests, bare scree mid-slope, sparse grass in valley
    norm_h = (elev - elev.min()) / max(float(elev.max() - elev.min()), 1e-6)
    lc = np.full((ny, nx), 60, dtype=np.uint8)  # bare / scree
    lc[norm_h > 0.72] = 70                     # snow / ice
    lc[norm_h < 0.24] = 30                     # alpine grassland
    lc[norm_h < 0.08] = 80                     # glacial stream / lake bed
    return elev, lc


def _synth_arunachal_valley(
    ny: int,
    nx: int,
    size_m: float,
    base_elev: float,
    relief: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deep dendritic forested valleys (Arunachal Pradesh regime)."""
    y = np.linspace(-1.0, 1.0, ny, dtype=np.float64)[:, None]
    x = np.linspace(-1.0, 1.0, nx, dtype=np.float64)[None, :]

    # Meandering main river valley
    meander = 0.18 * np.sin(3.4 * y) + 0.08 * np.cos(6.1 * y)
    main_val = np.exp(-((x - meander) / 0.17) ** 2)

    # Dendritic tributary valleys
    trib1 = 0.65 * np.exp(-(((y - 0.35 * x - 0.28) / 0.12) ** 2)) * (x > meander - 0.05)
    trib2 = 0.60 * np.exp(-(((y + 0.42 * x + 0.22) / 0.13) ** 2)) * (x < meander + 0.05)
    trib3 = 0.50 * np.exp(-(((y - 0.55 * x + 0.48) / 0.10) ** 2)) * (x > meander - 0.1)

    # Flanking steep forested walls
    flank = 0.55 * (1.0 - np.exp(-((x - meander) / 0.55) ** 2))
    ridge_w = 0.62 * np.exp(-((x + 0.72) ** 2 / 0.14 + (y + 0.15) ** 2 / 0.42))
    ridge_e = 0.68 * np.exp(-((x - 0.74) ** 2 / 0.14 + (y - 0.18) ** 2 / 0.40))
    spur_n = 0.48 * np.exp(-((x + 0.10) ** 2 / 0.18 + (y + 0.78) ** 2 / 0.09))

    noise_c = gaussian_filter(rng.standard_normal((ny, nx)), sigma=max(2.0, ny / 16.0))
    noise_m = gaussian_filter(rng.standard_normal((ny, nx)), sigma=max(1.2, ny / 40.0))
    noise_f = gaussian_filter(rng.standard_normal((ny, nx)), sigma=max(0.8, ny / 95.0))

    def _norm(arr: np.ndarray) -> np.ndarray:
        std = float(np.std(arr))
        return arr / std if std > 1e-9 else np.zeros_like(arr)

    rough = 0.14 * _norm(noise_c) + 0.09 * (1.0 - np.abs(_norm(noise_m))) + 0.03 * _norm(noise_f)
    raw = flank + ridge_w + ridge_e + spur_n - 0.85 * main_val - 0.48 * (trib1 + trib2 + trib3) + rough
    raw = raw - np.min(raw)
    raw = raw / max(float(np.max(raw)), 1e-9)
    elev = (base_elev + relief * (raw**1.08)).astype(np.float32)

    norm_h = (elev - elev.min()) / max(float(elev.max() - elev.min()), 1e-6)
    lc = np.full((ny, nx), 10, dtype=np.uint8)  # dense forest canopy
    lc[norm_h > 0.78] = 20                     # high-altitude shrub
    lc[norm_h > 0.90] = 60                     # exposed rock ridge
    lc[norm_h < 0.09] = 80                     # river channel
    lc[(norm_h >= 0.09) & (norm_h < 0.16)] = 90  # riparian wetland
    return elev, lc


def landcover_to_clutter_db(landcover_code: np.ndarray) -> np.ndarray:
    """Map ESA WorldCover integer classes to radar clutter penalty (dB)."""
    clutter = np.full(landcover_code.shape, 1.5, dtype=np.float32)
    for code, penalty_db in WORLDCOVER_CLUTTER_DB.items():
        clutter[landcover_code == code] = penalty_db
    return clutter


def try_fetch_copernicus_dem(
    *args: Any,
    **kwargs: Any,
) -> np.ndarray | None:
    """Removed: NETRA v3.0 uses 100% sovereign ISRO CartoDEM 30 m."""
    return None


def load_landcover_tif(
    tif_path: Path,
    lat_center: float,
    lon_center: float,
    size_m: float,
    target_shape: tuple[int, int],
) -> np.ndarray | None:
    """Load an external real land-cover GeoTIFF (e.g., ESA WorldCover / calibrated LISS-3) onto the AOI grid."""
    if not tif_path.exists():
        return None
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject, transform_bounds

    half_lat = (size_m * 0.5) / 111_320.0
    half_lon = (size_m * 0.5) / (111_320.0 * max(float(np.cos(np.deg2rad(lat_center))), 0.2))
    dst_wgs = (lon_center - half_lon, lat_center - half_lat, lon_center + half_lon, lat_center + half_lat)
    h, w = target_shape
    with rasterio.open(tif_path) as src:
        dst_bounds = transform_bounds("EPSG:4326", src.crs, *dst_wgs)
        dst_transform = from_bounds(*dst_bounds, w, h)
        dst = np.zeros((h, w), dtype=np.uint8)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=src.crs,
            resampling=Resampling.nearest,
        )
    if np.count_nonzero(dst) == 0:
        return None
    return dst


def load_aoi_tile(
    aoi_name: str,
    aoi_cfg: dict[str, Any],
    size_m: float,
    resolution_m: float,
    seed: int = 42,
    try_real_dem: bool = True,
    cache_dir: Path | None = None,
    landcover_tif: Path | None = None,
) -> TerrainTile:
    """Load an operational AOI tile (real Copernicus GLO-30 if available, else synthetic)."""
    n = int(round(size_m / resolution_m))
    shape = (n, n)
    regime = aoi_cfg.get("regime", "high_altitude_ridge")
    lat_c = float(aoi_cfg.get("lat_center", 34.15))
    lon_c = float(aoi_cfg.get("lon_center", 77.65))
    base_elev = float(aoi_cfg.get("base_elevation_m", 3000.0))
    relief = float(aoi_cfg.get("relief_m", 1600.0))

    # Deterministic per-AOI seed
    aoi_seed = seed + (101 if regime == "high_altitude_ridge" else 202)
    rng = np.random.default_rng(aoi_seed)

    # Always generate synthetic land cover fallback; override elevation if real DEM loads
    if regime == "forested_valley":
        elev_synth, lc = _synth_arunachal_valley(n, n, size_m, base_elev, relief, rng)
    else:
        elev_synth, lc = _synth_ladakh_ridge(n, n, size_m, base_elev, relief, rng)

    elev = elev_synth
    source = f"synthetic_{regime}"

    if try_real_dem and cache_dir is not None:
        carto_dir = cache_dir.parent / "isro" / "cartodem"
        real_elev = load_cartodem_tif(
            aoi_name=aoi_name,
            lat_center=lat_c,
            lon_center=lon_c,
            size_m=size_m,
            target_shape=shape,
            cartodem_dir=carto_dir,
        )
        if real_elev is not None:
            elev = real_elev
            source = "isro_cartodem_30m"
            norm_h = (elev - elev.min()) / max(float(elev.max() - elev.min()), 1e-6)
            if regime == "forested_valley":
                lc = np.full(shape, 10, dtype=np.uint8)
                lc[norm_h > 0.78] = 20
                lc[norm_h > 0.90] = 60
                lc[norm_h < 0.09] = 80
            else:
                lc = np.full(shape, 60, dtype=np.uint8)
                lc[norm_h > 0.72] = 70
                lc[norm_h < 0.24] = 30

    auto_lc = None
    auto_tag = ""
    if landcover_tif is None and cache_dir is not None:
        isro_cand = cache_dir.parent / "isro" / "liss3_centered" / f"{aoi_name}_isro_landcover.tif"
        wc_cand = cache_dir.parent / "worldcover" / f"{aoi_name}_worldcover_10m.tif"
        if isro_cand.exists():
            auto_lc = isro_cand
            auto_tag = "isro_liss3_l2"
        elif wc_cand.exists():
            auto_lc = wc_cand
            auto_tag = "worldcover10m"
    eff_lc_tif = landcover_tif if landcover_tif is not None else auto_lc
    if eff_lc_tif is not None:
        ext_lc = load_landcover_tif(eff_lc_tif, lat_c, lon_c, size_m, shape)
        if ext_lc is not None:
            lc = ext_lc
            tag = auto_tag if auto_tag else "real_landcover"
            source = f"{source}+{tag}"

    clutter_db = landcover_to_clutter_db(lc)

    # Priority mask: interior operational area excluding outer 2% border
    margin = max(2, int(round(0.02 * n)))
    priority_mask = np.zeros(shape, dtype=bool)
    priority_mask[margin : n - margin, margin : n - margin] = True

    return TerrainTile(
        aoi_name=aoi_name,
        label=str(aoi_cfg.get("label", aoi_name)),
        regime=regime,
        elevation_m=elev.astype(np.float32),
        clutter_db=clutter_db.astype(np.float32),
        landcover_code=lc,
        priority_mask=priority_mask,
        resolution_m=float(resolution_m),
        source=source,
        lat_center=lat_c,
        lon_center=lon_c,
    )
