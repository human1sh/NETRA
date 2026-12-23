# NETRA

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/) [![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](https://isocpp.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Case Study](https://img.shields.io/badge/Case%20Study-human1sh.github.io-d4953a.svg)](https://human1sh.github.io/projects/netra/)

[![CI](https://github.com/human1sh/NETRA/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/NETRA/actions/workflows/ci.yml)

**N**etwork **E**valuation for **T**errain-aware **R**adar & **O**ptical **A**rray Siting  
*(Unclassified reference implementation motivated by **iDEX DISC-X PS 59 — Defence Space Agency**)*

> **Unclassified Data Notice:** Terrain (`Cartosat-1 CartoDEM 30 m`, NRSC Bhoonidhi) and Weather (`INSAT-3DR` `CMK`, SAC MOSDAC) are real **ISRO** products. **Default Land Cover** uses validated **`ESA WorldCover 10 m`** (`2021 v200`), with an optional **`ResourceSat-2A LISS-3 L2`** (Dec 2026) **seasonal sovereign-source sensitivity test** via `--landcover-tif`. Uses generic parameterized radar/LWIR EO-IR envelopes and public atmospheric attenuation priors (`ITU-R P.838`, Koschmieder visibility); no classified weapon specs or operational coordinates.

---

## 1. Problem Formulation

Given a real `30 × 30 km` operational terrain tile and a budget of `K` radar + `M` EO-IR sensors, **where should they be sited to minimize terrain-masked blind zones under seasonal weather degradation—in under 50 ms per site on a single CPU core?**

Evaluated across two contrasting Indian terrain regimes using **real downloaded ISRO Cartosat-1 CartoDEM 30 m tiles** (NRSC Bhoonidhi):
- **`ladakh_ridge`** (`P5_PAN_CD_N34_000_E077_000_30m`): High-altitude steep valley-and-ridge terrain (`3150.8–5771.5 m`, mean `4244.4 m`), Winter Snow/Wind (`P90`) vs Clear (`P50`).
- **`arunachal_valley`** (`P5_PAN_CD_N27_000_E094_000_30m`): Deep dendritic forested valleys (`42.7–1923.6 m`, `99.7%` valid real coverage), Monsoon Fog/Cloud (`P90`) vs Clear (`P50`).

---

## 2. Headline Results (`ISRO CartoDEM 30 m` + generated land cover)

### Optimizer Ablation: Plain Greedy vs 1-Swap vs Simulated Annealing (`scripts/eval_greedy_vs_netra.py`)
Saved to `outputs/greedy_ablation.json`.

| AOI (`isro_cartodem_30m`) | Random Mean | Highest-Peak | Plain Greedy | Greedy + 1-Swap | Full NETRA (Swap + SA) | Gain from Swap / SA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ladakh_ridge`** | `20.00%` | `18.90%` | **`47.55%`** | `47.55%` | `47.55%` | **`+0.00 pp` / `+0.00 pp`** |
| **`arunachal_valley`** | `7.45%` | `8.51%` | **`23.84%`** | `23.84%` | `23.84%` | **`+0.00 pp` / `+0.00 pp`** |
| **`ladakh_ridge`** *(hard: 4R+3E, `2.4 km` sep)* | — | `21.05%` | **`60.26%`** | `60.17%` | `60.17%` | `−0.09 pp` / `+0.00 pp` |
| **`arunachal_valley`** *(hard: 4R+3E, `2.4 km` sep)* | — | `14.58%` | **`41.68%`** | `41.68%` | `41.68%` | `+0.00 pp` / `+0.00 pp` |

- **1-page siting briefs generated:** `outputs/siting_brief_ladakh_ridge.md`, `outputs/siting_brief_arunachal_valley.md` (`scripts/eval_optimizer_stress.py` → `outputs/optimizer_stress_test.json`).

- **Honest takeaway:** On both real CartoDEM AOIs, **plain submodular greedy achieves the exact same coverage** as greedy + 1-swap + simulated annealing (`+0.00 pp` incremental gain). Exact global optimality (`100.0%`) was only verified on `C(12, 2)` subsets.
- **Seasonal Sovereign-Source Sensitivity — `ResourceSat-2A LISS-3 L2` Land Cover (`scripts/build_isro_liss3_landcover.py` → `outputs/isro_100pct_landcover_comparison.json`):** Threshold-rule classification on exact centered Dec 2026 scenes (`100.0%` valid overlap) with **CartoDEM slope-masked water gate (`slope < 5°`)** reduces winter shadow-as-water misclassification (`22.7% → 2.65%` Ladakh, `46.9% → 0.00%` Arunachal). **`ESA WorldCover 10 m` remains the default land cover** because these December threshold rules are unvalidated against Indian ground truth:

| AOI (sensitivity vs `WC 10 m`) | `LISS-3` Scene ID | Coverage (ISRO vs `WC 10 m`) | Mean Clutter (ISRO vs `WC`) | Sites Matching `WC` |
| :--- | :--- | :---: | :---: | :---: |
| **`ladakh_ridge`** | `RA312DEC2026051961009500046PSANSTUC00GTDF` | **`47.14%`** vs `47.17%` | `0.44` vs `0.72 dB` | `0 / 4` *(Dec snow `60.4%`)* |
| **`arunachal_valley`** | `RA301DEC2026051804011200052PSANSTUC00GTDF` | **`25.25%`** vs `25.02%` | `4.52` vs `5.08 dB` | **`4 / 4`** *(tree `79.4%`)* |

  - *Why coverage matches despite low pixel correlation:* Pearson correlation vs annual 2021 `ESA WorldCover` is low (`r = 0.116` Ladakh, `0.054` Arunachal) because Dec 2026 winter snow differs from annual land cover and `LISS-3` is coarser (`24 m` vs `10 m`). Total coverage agrees within `0.03–0.23 pp` because **terrain masking dominates clutter**, not because the threshold maps agree pixel-for-pixel.

- **Independent `ESA WorldCover 10 m` Cross-Check (`scripts/eval_real_landcover_delta.py` → `outputs/real_landcover_delta.json`):**

| AOI (`isro_cartodem_30m` + real WorldCover) | Mean Clutter (elev → **real WC**) | Coverage (elev → **real WC**) | Sites Changed | Dominant Real Classes |
| :--- | :---: | :---: | :---: | :--- |
| **`ladakh_ridge`** | `0.79` → **`0.72 dB`** | `47.55%` → **`47.17%`** (`−0.37 pp`) | **`0 / 4`** | `bare 78.7%`, `grass 10.7%`, `moss 7.6%`, `snow 1.1%` |
| **`arunachal_valley`** | `4.15` → **`5.08 dB`** (`+0.93 dB`) | `23.84%` → **`25.02%`** (`+1.19 pp`) | **`2 / 4`** | `tree 90.5%`, `crop 5.7%`, `grass 1.8%`, `water 1.2%` |

  - **Takeaway:** In barren Ladakh, terrain dominates (`0/4` sites move); in forested Arunachal (`90.5%` tree cover), real canopy clutter shifts **2 of 4 chosen sites**!

| AOI (`isro_cartodem_30m`) | Season (P90) | Random Mean | Highest-Peak | **NETRA Optimized** | **Blind-Zone Drop vs Peak** | Clear (P50) | MC P10–P90 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ladakh High-Altitude Ridge** | Winter Snow/Wind | 20.0% | 18.9% | **47.5%** | **35.3%** | 52.4% | 46.2–47.7% |
| **Arunachal Forested Valley** | Monsoon Fog/Cloud | 7.4% | 8.5% | **23.8%** | **16.8%** | 32.3% | 21.2–25.4% |

*Primary metric: fraction of priority area with joint detection probability `P_joint ≥ 0.80` (with deployable slope mask `≤ 25°` pruning sheer cliffs: `230` feasible sites in Ladakh, `169` in Arunachal).*

- **Dead-zone-below-crest verified:** On real Arunachal dendritic gorges, `NETRA` delivers **`23.8%`** vs **`8.5%`** highest-peak (**`2.8×` peak**, **`16.8%`** blind-zone drop); in Ladakh, **`47.5%`** vs **`18.9%`** peak (**`2.5×` peak**, **`35.3%`** blind-zone drop).
- **Redundancy & dual-modal custody:** Adding the track-confirmation objective (`0.15 · E[P_radar · P_eoir]`) delivers **`25.0%`** redundant (`≥ 2` sensor) coverage and **`2.6%`** dual-modal overlap in Ladakh.
- **Real ISRO `INSAT-3DR` multi-date monsoon cloud climatology (`scripts/fetch_insat3dr_climatology.py` → `outputs/insat3dr_multidate_climatology.json`):** Extracted from 5 `SAC MOSDAC` HDF5 granules (`3RIMG_L2B_CMK`, `23:45 UTC`, `01–20 Jul 2025`):
  - **`ladakh_ridge` (`n = 786 px/date`):** `mean = 18.0%`, `P50 = 13.7%`, `P90 = 35.0%` (`min–max: 0.1%–48.4%`) — per-date: `01 Jul 15.0%`, `05 Jul 13.0%`, `10 Jul 0.1%`, `15 Jul 13.7%`, `20 Jul 48.4%`.
  - **`arunachal_valley` (`n = 846 px/date`):** `mean = 15.5%`, `P50 = 2.6%`, `P90 = 39.6%` (`min–max: 0.0%–48.0%`) — per-date: `01 Jul 0.0%`, `05 Jul 0.0%`, `10 Jul 27.1%`, `15 Jul 2.6%`, `20 Jul 48.0%`.
  - *(Replaces the earlier single `15 Jul 2025 22:15 UTC` snapshot which measured `88.7%` Ladakh / `96.4%` Arunachal cloud cover and `max 2.92 mm/hr` rain in Arunachal; 5 nocturnal `23:45 UTC` granules still omit daytime convective peaks and full seasonal cycles.)*
- **Uncertainty honesty:** Monte Carlo evaluation (`N = 40`) injects `±7.5 m` CartoDEM vertical RMSE (`σ_z`) and `±15%` weather jitter; `NETRA` bands stay strictly separated above `Highest-Peak` (`46.2–47.7%` vs `17.3–19.9%` in Ladakh; `21.2–25.4%` vs `7.9–8.8%` in Arunachal).

### Compiled C++17 Single-Core Engine (`O(R²)` Octant Radial Horizon-Slope DP)

| Grid | Python Reference | **C++17 (`netra_cpp`)** | Speedup | Max `|ΔP_d|` Parity | Coverage Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Tile (`1000×1000` @ `30 m`) — Radar** | `548.4 ms` | **`24.03 ms`** *(best `23.70 ms`)* | **`22.8×`** | `1.58e-06` | `0.00e+00` |
| **Full Tile (`1000×1000` @ `30 m`) — EO-IR** | — | **`15.56 ms`** | — | `5.96e-08` | `0.00e+00` |
| **Planning Grid (`200×200` @ `150 m`) — Radar** | `74.56 ms` | **`0.93 ms`** | **`80.3×`** | `1.58e-06` | `0.00e+00` |

*Target `< 50 ms` on single-core CPU achieved with >2× margin (`23.72 ms`) and parity 40× tighter than `1e-4`.*

### Independent `GDAL gdal_viewshed` Cross-Check, Exact Optimality & GeoJSON Export
Verified via `python3 scripts/verify_gdal_geojson_optimality.py` (`outputs/metrics_v3_verification.json`, `outputs/netra_siting.geojson`):

| AOI (`isro_cartodem_30m`) | `gdal_viewshed` IoU | F1 | Pixel Accuracy | Greedy vs Exact Global Opt (`C(12,2)`) |
| :--- | :---: | :---: | :---: | :---: |
| **`ladakh_ridge`** | **`0.9757`** | **`0.9877`** | **`99.65%`** | **`100.00%`** (`0.000%` gap) |
| **`arunachal_valley`** | **`0.9893`** | **`0.9946`** | **`99.64%`** | **`100.00%`** (`0.000%` gap) |

---

## 3. Physics & Optimization Architecture

- **Radar (`K = 2` sites, X-band `9.4 GHz`):** Effective Earth radius `R_eff = (4/3) · R_earth`, `O(R²)` octant radial horizon-slope DP LOS, `R⁻⁴` SNR budget, two-way `ITU-R P.838` rain attenuation, grazing-angle & first Fresnel zone clearance penalties, clutter attenuation proxy → logistic `P_d(x, y)`.
- **EO-IR (`M = 2` sites, LWIR thermal `8–12 µm`):** Straight-line geometric LOS viewshed, Koschmieder visibility extinction scaled for LWIR (`0.40×` visible `β`), partial cloud penetration factor (`0.50`), and solar azimuth/elevation glare-sector penalty.
- **Joint Multi-Sensor Array:** `P_joint(x, y) = 1 − Π_i (1 − P_{d,i}(x, y))`, optimized via **plain greedy submodular maximization** *(optional 1-swap local search + simulated annealing hooks are available in code for larger `k`/tighter constraints, but add `+0.00 pp` on both current AOIs)*.
- **ISRO Sovereign Data Integration (`src/netra/isro_ingest.py`):** Authenticated STAC/API clients for **NRSC Bhoonidhi** (`CartoSat-1_PAN_CartoDEM_30m`, `ResourceSat-2A_LISS3_L2`, `EOS-04_SAR-MRS_L2B` — verified online for both AOIs) and **SAC MOSDAC** (`INSAT-3DR` `3RIMG_L2B_CMK`, `3RIMG_L2B_HEM`, `3RIMG_L1C_ASIA_MER`). Credentials are read from local `.env` (strictly gitignored).

---

## 4. Key Diagnostic Figures

![Coverage Comparison — Ladakh](outputs/02_coverage_comparison.png)
![Coverage Comparison — Arunachal](outputs/11_arunachal_coverage_comparison.png)
![C++17 Benchmark & Parity](outputs/09_cpp_benchmark_and_parity.png)

All **17 numbered diagnostic figures** (terrain relief, blind-zone deltas, dead-zone cross-sections, dual-modal monsoon collapse, `P50` vs `P90` envelopes, Monte Carlo histograms, budget Pareto frontiers, radar SNR/slope maps, and atmospheric physics curves) are saved in `outputs/`.

---

## 5. Quickstart

```bash
# 1. Build C++17 kernel + pybind11 extension + unit tests
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j$(nproc)
ctest --test-dir cpp/build --output-on-failure

# 2. Run Python tests & linter
ruff check .
pytest -v

# 3. Run full pipeline (uses ISRO CartoDEM 30 m + INSAT-3DR; add --synthetic-only to run offline)
python3 main.py

# 4. User-driven siting CLI overrides (area, sensor counts, mast height, optional real land-cover GeoTIFF)
python3 main.py --aoi ladakh_ridge --n-radar 3 --n-eoir 2 --mast-height-m 18.0 --landcover-tif path/to/landcover.tif
```

---

## 6. Repository Map

```text
NETRA/
├── SPEC.md                 # Scope, physics equations & compute target
├── Readme.md               # This file
├── pyproject.toml          # Packaging, ruff & pytest config
├── configs/config.yaml     # AOIs, generic sensor & seasonal parameters
├── src/netra/
│   ├── dem.py              # ISRO CartoDEM 30 m loader, synthetic regimes & clutter proxy
│   ├── atmosphere.py       # ITU-R P.838, Koschmieder visibility & solar glare
│   ├── propagation.py      # O(R²) octant DP radar & LWIR EO-IR forward models
│   ├── optimizer.py        # Random, highest-peak & greedy submodular + 1-swap + SA
│   ├── uncertainty.py      # Monte Carlo DEM ±σ_z + weather envelopes
│   ├── benchmark.py        # Python vs C++17 parity & latency benchmark
│   ├── isro_ingest.py      # ISRO Bhoonidhi & MOSDAC authenticated API client
│   └── visualize.py        # 17 publication-grade numbered PNG figures
├── cpp/
│   ├── CMakeLists.txt
│   └── src/                # C++17 core, CLI bench, CTest suite & pybind11 wrapper
├── tests/test_pipeline.py  # Physics, optimizer, uncertainty & C++17 parity tests
├── main.py                 # End-to-end runner
└── outputs/                # metrics.json, mission_report.md, 17 PNGs & ISRO catalog probe
```

## 7. License

MIT License — unclassified public-data reference simulator.

---

## What a Hiring Team Can Reuse Tomorrow
- **Native Engine:** `cpp/` (`netra_cpp`, `O(R²)` octant horizon-slope DP: `24.03 ms` full `1000×1000` tile, `0.93 ms` planning grid, max `|ΔP_d| = 1.58e-06`).
- **Verified Benchmarks & Exports:** `outputs/greedy_ablation.json` (steep canyons: plain greedy matches 1-swap + SA), **`outputs/extra_aois_eval.json`** (**4-regime generalization on real ISRO `CartoDEM 30 m`:** coastal `vizag_coast` `[0.0, 446.9] m` `rand=35.19% / peak=41.66% / greedy=58.05% / full=59.71%` **`+1.66 pp`** over greedy; desert `jaisalmer_desert` `[87.3, 159.2] m` `rand=81.22% / peak=82.41% / greedy=96.90% / full=97.90%` **`+1.00 pp`** over greedy), `outputs/real_landcover_delta.json`, `outputs/insat3dr_multidate_climatology.json`, GeoJSON exports, `Dockerfile`, and CI.
