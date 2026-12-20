"""ISRO Bhoonidhi & MOSDAC sovereign data ingestor for NETRA.

Reads BHOONIDHI_USER / BHOONIDHI_PASS / MOSDAC_USER / MOSDAC_PASS from
NETRA/.env (or environment variables). Never logs or prints secrets.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

BHOONIDHI_BASE = "https://bhoonidhi-api.nrsc.gov.in"
MOSDAC_TOKEN_URL = "https://mosdac.gov.in/download_api/gettoken"
MOSDAC_SEARCH_URL = "https://mosdac.gov.in/apios/datasets.json"
MOSDAC_DOWNLOAD_URL = "https://mosdac.gov.in/download_api/download"


def load_env_file(env_path: Path) -> dict[str, str]:
    """Minimal .env parser without printing values."""
    out: dict[str, str] = {}
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("BHOONIDHI_USER", "BHOONIDHI_PASS", "MOSDAC_USER", "MOSDAC_PASS"):
        if k in os.environ and os.environ[k]:
            out[k] = os.environ[k]
    return out


def bhoonidhi_token(env: dict[str, str], timeout: int = 25) -> str:
    r = requests.post(
        f"{BHOONIDHI_BASE}/auth/token",
        json={
            "userId": env["BHOONIDHI_USER"],
            "password": env["BHOONIDHI_PASS"],
            "grant_type": "password",
        },
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    tok = data.get("access_token") or data.get("accessToken") or data.get("token")
    if not tok:
        raise RuntimeError(f"Bhoonidhi auth returned no token; keys={list(data.keys())}")
    return str(tok)


def bhoonidhi_search(
    token: str,
    collection: str,
    bbox: list[float],
    limit: int = 5,
    datetime_range: str | None = None,
    online_only: bool = True,
    timeout: int = 30,
) -> list[dict[str, Any]]:
    body: dict[str, Any] = {
        "collections": [collection],
        "bbox": bbox,
        "limit": limit,
    }
    if online_only:
        body["filter"] = {"args": [{"property": "Online"}, "Y"], "op": "eq"}
        body["filter-lang"] = "cql2-json"
    if datetime_range:
        body["datetime"] = datetime_range

    r = requests.post(
        f"{BHOONIDHI_BASE}/data/search",
        json=body,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        timeout=timeout,
    )
    r.raise_for_status()
    return list(r.json().get("features") or [])


def mosdac_token(env: dict[str, str], timeout: int = 25) -> str:
    r = requests.post(
        MOSDAC_TOKEN_URL,
        json={"username": env["MOSDAC_USER"], "password": env["MOSDAC_PASS"]},
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    tok = data.get("access_token") or data.get("token")
    if not tok:
        raise RuntimeError(f"MOSDAC auth returned no token; keys={list(data.keys())}")
    return str(tok)


def mosdac_search(
    dataset_id: str,
    start_date: str,
    end_date: str,
    count: int = 12,
    timeout: int = 25,
) -> list[dict[str, Any]]:
    r = requests.get(
        MOSDAC_SEARCH_URL,
        params={
            "datasetId": dataset_id,
            "startTime": start_date,
            "endTime": end_date,
            "count": count,
        },
        timeout=timeout,
    )
    r.raise_for_status()
    return list(r.json().get("entries") or [])


def probe_isro_catalog(env_path: Path, out_manifest: Path) -> dict[str, Any]:
    """Authenticate and discover online ISRO granules for NETRA AOIs."""
    env = load_env_file(env_path)
    aois = {
        "ladakh_ridge": [77.45, 33.95, 77.85, 34.35],
        "arunachal_valley": [94.15, 27.75, 94.55, 28.15],
    }
    bhoon_collections = [
        "CartoSat-1_PAN_CartoDEM_30m",
        "ResourceSat-2A_LISS3_L2",
        "EOS-04_SAR-MRS_L2B",
    ]
    report: dict[str, Any] = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "bhoonidhi": {},
        "mosdac": {},
    }

    # --- Bhoonidhi probe ---
    try:
        btok = bhoonidhi_token(env)
        report["bhoonidhi"]["auth"] = "ok"
        for aoi, bbox in aois.items():
            report["bhoonidhi"][aoi] = {}
            for col in bhoon_collections:
                try:
                    feats = bhoonidhi_search(btok, col, bbox, limit=5, online_only=True)
                    if not feats:
                        feats = bhoonidhi_search(btok, col, bbox, limit=5, online_only=False)
                        tag = "catalog_only"
                    else:
                        tag = "online"
                    report["bhoonidhi"][aoi][col] = {
                        "status": tag,
                        "count": len(feats),
                        "sample_ids": [str(f.get("id", "")) for f in feats[:3]],
                    }
                    print(f"[BHOONIDHI] {aoi} / {col}: {tag} ({len(feats)} hits)")
                except Exception as exc:
                    report["bhoonidhi"][aoi][col] = {"status": "error", "error": str(exc)[:180]}
                    print(f"[BHOONIDHI] {aoi} / {col}: error ({str(exc)[:100]})")
    except Exception as exc:
        report["bhoonidhi"]["auth"] = f"error: {str(exc)[:180]}"
        print(f"[BHOONIDHI] auth error: {str(exc)[:120]}")

    # --- MOSDAC probe ---
    mosdac_queries = [
        ("3RIMG_L2B_CMK", "2025-07-15", "2025-07-15", "monsoon_cloud_mask"),
        ("3RIMG_L2B_HEM", "2025-07-15", "2025-07-15", "monsoon_rain_rate"),
        ("3RIMG_L2B_FOG", "2025-01-15", "2025-01-15", "winter_fog"),
        ("3RIMG_L1C_ASIA_MER", "2025-07-15", "2025-07-15", "monsoon_l1c"),
    ]
    try:
        _mtok = mosdac_token(env)
        report["mosdac"]["auth"] = "ok"
        for ds_id, d0, d1, label in mosdac_queries:
            try:
                entries = mosdac_search(ds_id, d0, d1, count=12)
                report["mosdac"][label] = {
                    "dataset_id": ds_id,
                    "date": d0,
                    "count": len(entries),
                    "sample": [
                        {"id": str(e.get("id", "")), "identifier": str(e.get("identifier", ""))}
                        for e in entries[:2]
                    ],
                }
                print(f"[MOSDAC] {label} ({ds_id} @ {d0}): {len(entries)} entries")
            except Exception as exc:
                report["mosdac"][label] = {"dataset_id": ds_id, "error": str(exc)[:180]}
                print(f"[MOSDAC] {label} ({ds_id}): error ({str(exc)[:100]})")
    except Exception as exc:
        report["mosdac"]["auth"] = f"error: {str(exc)[:180]}"
        print(f"[MOSDAC] auth error: {str(exc)[:120]}")

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
