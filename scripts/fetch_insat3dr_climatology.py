"""Pull 5 real monsoon INSAT-3DR 3RIMG_L2B_CMK HDF5 frames from SAC MOSDAC
and compute multi-date cloud-fraction climatology (mean, P50, P90, min, max)
over NETRA's Ladakh & Arunachal AOIs.

Saves: outputs/insat3dr_multidate_climatology.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from netra.isro_ingest import MOSDAC_DOWNLOAD_URL, load_env_file, mosdac_search, mosdac_token  # noqa: E402

DATES = ["2025-07-01", "2025-07-05", "2025-07-10", "2025-07-15", "2025-07-20"]
AOIS = {
    "ladakh_ridge": (33.5, 34.8, 77.0, 78.3),
    "arunachal_valley": (27.0, 28.3, 93.7, 95.0),
}


def _extract_cloud_frac(h5_path: Path, lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> tuple[float, int]:
    with h5py.File(h5_path, "r") as hf:
        lat = np.asarray(hf["Latitude"][:], dtype=np.float32) / 100.0
        lon = np.asarray(hf["Longitude"][:], dtype=np.float32) / 100.0
        cmk = np.asarray(hf["CMK"][0], dtype=np.int16)
    mask = (lat >= lat_min) & (lat <= lat_max) & (lon >= lon_min) & (lon <= lon_max) & (cmk >= 0) & (cmk <= 3)
    n = int(mask.sum())
    if n == 0:
        return float("nan"), 0
    # CMK: 0 = clear, 1 = probably clear, 2 = probably cloudy, 3 = cloudy
    cloudy = float(np.mean(cmk[mask] >= 2)) * 100.0
    return round(cloudy, 2), n


def main() -> None:
    env = load_env_file(ROOT / ".env")
    tok = mosdac_token(env)
    cache_dir = ROOT / "data" / "isro" / "mosdac"
    cache_dir.mkdir(parents=True, exist_ok=True)
    hdr = {"Authorization": f"Bearer {tok}"}

    per_date: list[dict[str, Any]] = []
    for dt in DATES:
        entries = mosdac_search("3RIMG_L2B_CMK", dt, dt, count=4)
        if not entries:
            continue
        ent = entries[0]
        eid = str(ent.get("id", ""))
        ident = str(ent.get("identifier", f"{dt}.h5"))
        # Reuse existing 15 Jul file if present
        existing = list(cache_dir.glob(f"*{ident}"))
        h5_path = existing[0] if existing else cache_dir / f"clim__{ident}"
        if not h5_path.exists() or h5_path.stat().st_size < 100_000:
            r = requests.get(MOSDAC_DOWNLOAD_URL, params={"id": eid}, headers=hdr, timeout=90, stream=True)
            r.raise_for_status()
            with h5_path.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        fh.write(chunk)
        row: dict[str, Any] = {"date": dt, "identifier": ident}
        for aoi, bb in AOIS.items():
            cf, n = _extract_cloud_frac(h5_path, *bb)
            row[aoi] = {"cloud_pct": cf, "n_px": n}
        per_date.append(row)
        print(f"  {dt} ({ident}): Ladakh={row['ladakh_ridge']['cloud_pct']:.1f}% | Arunachal={row['arunachal_valley']['cloud_pct']:.1f}%")

    summary: dict[str, Any] = {}
    for aoi in AOIS:
        vals = [r[aoi]["cloud_pct"] for r in per_date if np.isfinite(r[aoi]["cloud_pct"])]
        arr = np.asarray(vals, dtype=np.float64)
        summary[aoi] = {
            "n_dates": int(arr.size),
            "cloud_pct_mean": round(float(arr.mean()), 1),
            "cloud_pct_p50": round(float(np.percentile(arr, 50)), 1),
            "cloud_pct_p90": round(float(np.percentile(arr, 90)), 1),
            "cloud_pct_min": round(float(arr.min()), 1),
            "cloud_pct_max": round(float(arr.max()), 1),
        }
        print(f"=== {aoi}: mean={summary[aoi]['cloud_pct_mean']}% P50={summary[aoi]['cloud_pct_p50']}% P90={summary[aoi]['cloud_pct_p90']}% [{summary[aoi]['cloud_pct_min']}%–{summary[aoi]['cloud_pct_max']}%] ===")

    out_path = ROOT / "outputs" / "insat3dr_multidate_climatology.json"
    out_path.write_text(json.dumps({"dates": DATES, "per_date": per_date, "summary": summary}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
