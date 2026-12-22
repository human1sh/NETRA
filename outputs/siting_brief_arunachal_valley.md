# NETRA 1-Page Siting Brief — arunachal_valley

- **Terrain source:** `isro_cartodem_30m` (200×200 @ 150 m)
- **Weather envelope:** `Monsoon Fog/Cloud (P90)` (single-date `INSAT-3DR` snapshot)
- **Asset budget:** `4` radars + `3` EO-IR sensors (`min_sep = 2,400 m`, `P_joint >= 0.80`)
- **Covered / Blind zone:** **`41.68%` covered** · **`58.32%` blind zone** (vs Highest-Peak `14.58%`)
- **Optimizer check:** Plain greedy `41.68%` vs +1-swap `41.68%` (`+0.00 pp`) vs +SA `41.68%` (`+0.00 pp`)

## Recommended Sites (Grid Coordinates)
| # | Sensor | `(row, col)` | Elevation |
|---:|---|---:|---:|
| 1 | `radar` | `(146, 126)` | `863.2 m` |
| 2 | `radar` | `(16, 136)` | `692.2 m` |
| 3 | `radar` | `(86, 156)` | `633.4 m` |
| 4 | `radar` | `(106, 66)` | `797.4 m` |
| 5 | `eoir` | `(156, 66)` | `446.9 m` |
| 6 | `eoir` | `(126, 16)` | `449.7 m` |
| 7 | `eoir` | `(96, 106)` | `735.9 m` |

## Assumptions & What This Does Not Show
- Land cover/clutter defaults to elevation-threshold proxy until calibrated reflectance/WorldCover raster is passed via `--landcover-tif`.
- Weather uses a staged `INSAT-3DR` snapshot (`15 Jul 2025`), not multi-year climatology.
- Sensor parameters use generic unclassified radar/LWIR envelopes (no restricted system specs).
