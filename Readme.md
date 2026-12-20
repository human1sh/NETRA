# NETRA

**N**etwork **E**valuation for **T**errain-aware **R**adar & **O**ptical **A**rray Siting  
*(Unclassified reference implementation motivated by **iDEX DISC-X PS 59 — Defence Space Agency**)*

> **Unclassified Notice:** Uses only public `30 m` DEMs (`Copernicus DEM GLO-30`), generic parameterized radar/LWIR EO-IR envelopes, and public atmospheric attenuation priors (`ITU-R P.838`, Koschmieder visibility). No classified weapon specifications or operational coordinates.

---

## 1. Problem Formulation

Given a real `30 × 30 km` operational terrain tile and a budget of `K` radar + `M` EO-IR sensors, **where should they be sited to minimize terrain-masked blind zones under seasonal weather degradation—in under 50 ms per site on a single CPU core?**

Evaluated across two contrasting Indian terrain regimes using **real downloaded Copernicus DEM GLO-30 tiles**:
- **`ladakh_ridge`** (`Copernicus_DSM_COG_10_N34_00_E077_00_DEM`): High-altitude steep valley-and-ridge terrain (`3177.0–5803.5 m`, mean `4270.6 m`), Winter Snow/Wind (`P90`) vs Clear (`P50`).
- **`arunachal_valley`** (`Copernicus_DSM_COG_10_N27_00_E094_00_DEM`): Deep dendritic forested valleys (`188.2–1815.0 m`, mean `790.9 m`), Monsoon Fog/Cloud (`P90`) vs Clear (`P50`).

---

## 2. Headline Results (`copernicus_glo30`)

| AOI (`copernicus_glo30`) | Season (P90) | Random Mean | Highest-Peak | **NETRA Optimized** | **Blind-Zone Drop vs Peak** | Clear (P50) | MC P10–P90 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ladakh High-Altitude Ridge** | Winter Snow/Wind | 19.0% | 18.8% | **47.7%** | **35.6%** | 52.3% | 45.9–47.9% |
| **Arunachal Forested Valley** | Monsoon Fog/Cloud | 8.5% | 4.3% | **24.6%** | **21.2%** | 37.3% | 22.8–26.3% |

*Primary metric: fraction of priority area with joint detection probability `P_joint ≥ 0.80`.*

- **Dead-zone-below-crest verified:** On real Arunachal dendritic gorges, naive highest-peak siting collapses to **`4.3%`** coverage (half of random's `8.5%`), while `NETRA` reaches **`24.6%`** (`5.7×` peak).
- **Redundancy & seasonality:** Ladakh reaches **`12.9%`** redundant (`≥ 2` sensor) coverage (`0.2%` dual-modal in winter); clear-sky (`P50`) coverage rises to **`52.3%`** (Ladakh) and **`37.3%`** (Arunachal).
- **Uncertainty honesty:** Monte Carlo evaluation (`N = 40`) injects `±6.5 m` DEM vertical RMSE (`σ_z`) and `±15%` weather jitter; `NETRA` bands stay strictly separated above `Highest-Peak` (`45.9–47.9%` vs `17.3–19.6%` in Ladakh; `22.8–26.3%` vs `3.6–4.8%` in Arunachal).

### Compiled C++17 Single-Core Engine (`O(R²)` Octant Radial Horizon-Slope DP)

| Grid | Python Reference | **C++17 (`netra_cpp`)** | Speedup | Max `|ΔP_d|` Parity | Coverage Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full Tile (`1000×1000` @ `30 m`) — Radar** | `530.7 ms` | **`23.72 ms`** *(best `23.35 ms`)* | **`22.4×`** | `2.32e-06` | `0.00e+00` |
| **Full Tile (`1000×1000` @ `30 m`) — EO-IR** | — | **`16.39 ms`** | — | `5.96e-08` | `0.00e+00` |
| **Planning Grid (`200×200` @ `150 m`) — Radar** | `70.98 ms` | **`0.89 ms`** | **`79.9×`** | `2.32e-06` | `0.00e+00` |

*Target `< 50 ms` on single-core CPU achieved with >2× margin (`23.72 ms`) and parity 40× tighter than `1e-4`.*

---

## 3. Physics & Optimization Architecture

- **Radar (`K = 2` sites, X-band `9.4 GHz`):** Effective Earth radius `R_eff = (4/3) · R_earth`, `O(R²)` octant radial horizon-slope DP LOS, `R⁻⁴` SNR budget, two-way `ITU-R P.838` rain attenuation, grazing-angle & first Fresnel zone clearance penalties, clutter attenuation proxy → logistic `P_d(x, y)`.
- **EO-IR (`M = 2` sites, LWIR thermal `8–12 µm`):** Straight-line geometric LOS viewshed, Koschmieder visibility extinction scaled for LWIR (`0.40×` visible `β`), partial cloud penetration factor (`0.50`), and solar azimuth/elevation glare-sector penalty.
- **Joint Multi-Sensor Array:** `P_joint(x, y) = 1 − Π_i (1 − P_{d,i}(x, y))`, optimized via **greedy submodular maximization + 1-swap local search + simulated annealing**.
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

# 3. Run full pipeline (downloads public Copernicus GLO-30 COG tiles; add --synthetic-only to run offline)
python3 main.py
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
│   ├── dem.py              # Copernicus GLO-30 loader, synthetic regimes & clutter proxy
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
