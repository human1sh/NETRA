"""Derive real sovereign ISRO land cover classes from ResourceSat-2A LISS-3 L2 bands.

Uses real downloaded Bhoonidhi scenes:
  - BAND2: Green (520-590 nm)
  - BAND3: Red   (620-680 nm)
  - BAND4: NIR   (770-860 nm)
  - BAND5: SWIR  (1550-1700 nm)

Computes:
  - NDVI  = (NIR - Red)   / (NIR + Red)
  - MNDWI = (Green - SWIR) / (Green + SWIR)
  - NDSI  = (Green - SWIR) / (Green + SWIR)  (with high brightness threshold for snow/ice)

Maps valid pixels into simplified clutter classes:
  - 80: Water (MNDWI > 0.15 and NIR < 0.25)
  - 70: Snow/Ice (NDSI > 0.40 and Green > 0.30)
  - 10: Dense tree cover / forest (NDVI > 0.45)
  - 20: Shrubland (0.25 < NDVI <= 0.45)
  - 30: Grassland / sparse vegetation (0.12 < NDVI <= 0.25)
  - 60: Bare / rock / scree (otherwise)

Saves: outputs/liss3_landcover_stats.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES = {
    10: "tree_cover",
    20: "shrubland",
    30: "grassland",
    60: "bare_rock",
    70: "snow_ice",
    80: "water",
}


def analyze_scene(aoi_name: str, scene_dir: Path, step: int = 8) -> dict[str, Any]:
    b2p = list(scene_dir.rglob("BAND2.tif"))[0]
    b3p = list(scene_dir.rglob("BAND3.tif"))[0]
    b4p = list(scene_dir.rglob("BAND4.tif"))[0]
    b5p = list(scene_dir.rglob("BAND5.tif"))[0]

    with rasterio.open(b2p) as ds2, rasterio.open(b3p) as ds3, rasterio.open(b4p) as ds4, rasterio.open(b5p) as ds5:
        wgs_bounds = [round(float(x), 4) for x in transform_bounds(ds2.crs, "EPSG:4326", *ds2.bounds)]
        crs_str = str(ds2.crs)
        g = ds2.read(1)[::step, ::step].astype(np.float32)
        r = ds3.read(1)[::step, ::step].astype(np.float32)
        n = ds4.read(1)[::step, ::step].astype(np.float32)
        s = ds5.read(1)[::step, ::step].astype(np.float32)

    valid = (g > 0) & (r > 0) & (n > 0) & (s > 0)
    # Normalize uint16 DN to [0, 1] scale for relative spectral thresholds
    scale = max(float(np.percentile(g[valid], 99.5)), 1.0)
    gn, rn, nn, sn = g / scale, r / scale, n / scale, s / scale

    eps = 1e-6
    ndvi = (nn - rn) / (nn + rn + eps)
    mndwi = (gn - sn) / (gn + sn + eps)

    lc = np.full(g.shape, 60, dtype=np.uint8)
    lc[ndvi > 0.12] = 30
    lc[ndvi > 0.25] = 20
    lc[ndvi > 0.45] = 10
    lc[(mndwi > 0.40) & (gn > 0.30)] = 70  # bright snow/ice
    lc[(mndwi > 0.15) & (nn < 0.25)] = 80  # dark water

    lc_valid = lc[valid]
    total = int(lc_valid.size)
    dist = {}
    for code, cname in CLASS_NAMES.items():
        cnt = int(np.sum(lc_valid == code))
        dist[cname] = {"code": code, "pct": round(100.0 * cnt / max(total, 1), 2)}

    return {
        "aoi": aoi_name,
        "scene_id": b2p.parent.name,
        "crs": crs_str,
        "wgs84_bounds": wgs_bounds,
        "sampled_valid_px": total,
        "ndvi_median": round(float(np.median(ndvi[valid])), 3),
        "mndwi_median": round(float(np.median(mndwi[valid])), 3),
        "landcover_distribution": dist,
    }


def main() -> None:
    out = {}
    for aoi in ("ladakh_ridge", "arunachal_valley"):
        sdir = ROOT / "data" / "isro" / "liss3" / aoi
        if not sdir.exists():
            continue
        res = analyze_scene(aoi, sdir)
        out[aoi] = res
        print(f"=== {aoi} ({res['scene_id']}) | NDVI med={res['ndvi_median']} ===")
        for cname, info in res["landcover_distribution"].items():
            if info["pct"] > 0:
                print(f"  {cname:12s} (code {info['code']}): {info['pct']:5.2f}%")

    out_path = ROOT / "outputs" / "liss3_landcover_stats.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
