# NETRA 1-Page Siting Brief — ladakh_ridge

- **Terrain source:** `isro_cartodem_30m` (200×200 @ 150 m)
- **Weather envelope:** `Winter Snow/Wind (P90)` (single-date `INSAT-3DR` snapshot)
- **Asset budget:** `4` radars + `3` EO-IR sensors (`min_sep = 2,400 m`, `P_joint >= 0.80`)
- **Covered / Blind zone:** **`60.17%` covered** · **`39.83%` blind zone** (vs Highest-Peak `21.05%`)
- **Optimizer check:** Plain greedy `60.26%` vs +1-swap `60.17%` (`-0.09 pp`) vs +SA `60.17%` (`+0.00 pp`)

## Recommended Sites (Grid Coordinates)
| # | Sensor | `(row, col)` | Elevation |
|---:|---|---:|---:|
| 1 | `radar` | `(146, 46)` | `3320.1 m` |
| 2 | `radar` | `(186, 76)` | `3419.7 m` |
| 3 | `radar` | `(36, 36)` | `4842.2 m` |
| 4 | `radar` | `(106, 176)` | `5562.3 m` |
| 5 | `eoir` | `(16, 166)` | `4767.8 m` |
| 6 | `eoir` | `(136, 66)` | `3200.6 m` |
| 7 | `eoir` | `(146, 166)` | `4745.7 m` |

## Assumptions & What This Does Not Show
- Land cover/clutter defaults to elevation-threshold proxy until calibrated reflectance/WorldCover raster is passed via `--landcover-tif`.
- Weather uses a staged `INSAT-3DR` snapshot (`15 Jul 2025`), not multi-year climatology.
- Sensor parameters use generic unclassified radar/LWIR envelopes (no restricted system specs).
