# SPEC.md — NETRA
**N**etwork **E**valuation for **T**errain-aware **R**adar & **O**ptical **A**rray Siting  
*(Official Motivation: **iDEX DISC-X PS 59 — Defence Space Agency**, "Geo-spatial Artificial Intelligence based Multi-Sensor (Optical/Radar) Siting Simulator")*

> **Unclassified Notice:** Uses only public `30 m` DEMs (`Copernicus GLO-30` / `SRTM`), `WorldCover` land cover, and `ERA5` seasonal climatology, with parameterized generic radar/EO envelopes. No classified weapon specs or operational coordinates.

---

## 1. Question (One Sentence)
Given a real `30×30 km` operational terrain tile and a budget of `K` radar + `M` optical/EO-IR sensors, **where should they be sited to minimize blind zones under real terrain masking and seasonal weather degradation—in milliseconds on CPU?**

## 2. Target AOIs (Real Indian Terrain Regimes)
1. **High-Altitude Ridge (`ladakh_ridge`):** Steep valley-and-ridge terrain (severe radar masking, sharp dead zones right below crests, cold/clear vs winter snow/wind).
2. **Northeast Forested Valley (`arunachal_valley`):** Deep dendritic valleys + dense foliage clutter + monsoon fog/cloud obscuration (where optical collapses and radar fills gaps).
3. *(Optional 3rd check)* **Coastal Approach (`konkan_harbor`):** Sea-horizon ducting/clutter + coastal rain attenuation.

## 3. Public Data & Licences
- **Terrain DEM:** `Copernicus DEM GLO-30` (`30 m`, ESA/Airbus open licence) or `SRTM 1-arcsec` (`30 m`, public domain).
- **Surface Clutter / Land Cover:** `ESA WorldCover 10 m` (CC BY 4.0) resampled to `30 m` grid.
- **Atmospheric Climatology:** `ERA5` monthly/seasonal cloud cover, visibility/fog proxy, humidity & precipitation (`CDS` open licence).

## 4. Forward Sensor-Physics Models
- **Radar Sensor Model (`K` sites):**
  - Effective Earth radius `R_eff = (4/3) * R_earth` (standard atmospheric refraction).
  - Radial DEM terrain-masking line-of-sight + minimum grazing angle & Fresnel clearance flag.
  - One-way/two-way rain attenuation (`ITU-R P.838` approximation from `ERA5` rain rate) and clutter penalty from `WorldCover`.
  - Output: continuous SNR margin map (dB) → probabilistic detection `P_d(x, y)`.
- **Optical / EO-IR Sensor Model (`M` sites):**
  - Exact DEM terrain line-of-sight viewshed with mast/tower height `h_s`.
  - Atmospheric extinction via Koschmieder visibility & seasonal `ERA5` cloud/fog probability (`P50` clear vs `P90` degraded).
  - Solar azimuth/elevation glare-sector penalty indicator (daytime EO).
- **Joint Multi-Sensor Coverage:**
  - `P_joint(x, y) = 1 - Π_i (1 - P_d,i(x, y))` across all `K + M` sensors.
  - Also tracks **redundancy** (`>= 2` sensors covering `(x, y)`) and **modality diversity** (radar + EO).

## 5. Baselines to Beat
1. **Random feasible placement** (averaged over `N` seeds).
2. **Naive highest-peak siting** (places sensors at top-elevation peaks — intentionally exposes the classic *dead-zone-below-crest* failure mode in steep terrain!).
3. **NETRA Physics-Optimised Placement:** Greedy submodular maximization + local swap / simulated annealing refinement on `P_joint`.

## 6. Metrics with Uncertainty
- **Primary coverage:** Fraction of priority area with `P_joint >= 0.80` (mean + `P10/P90` across Monte Carlo DEM error `±σ_z` and seasonal weather draws).
- **Blind-zone reduction:** `%` drop in uncovered area vs highest-peak baseline.
- **Redundancy score:** Fraction covered by `>= 2` independent sensors.
- **Calibration / honesty:** Explicit `P50` (clear) vs `P90` (monsoon/fog degraded) reliability envelopes.

## 7. Edge / Compute Target
- **Compiled C++17 radial ray-march kernel** (`cpp/src/netra_engine.cpp` + `pybind11` or CLI binary + `ctest`) evaluating a full `30×30 km` (`1000×1000` @ `30 m`) candidate site in **< 50 ms on single-core CPU**, with exact parity check vs Python reference (`<= 1e-4` coverage diff).

## 8. File Map
```text
NETRA/
├── SPEC.md
├── HANDOFF.md
├── Readme.md
├── pyproject.toml
├── configs/
│   └── config.yaml
├── src/netra/
│   ├── __init__.py
│   ├── dem.py             # DEM loading, synthetic test ridge fallback, tile prep
│   ├── propagation.py     # 4/3 Earth radar LOS/SNR + EO-IR viewshed/extinction
│   ├── atmosphere.py      # ERA5/seasonal cloud, fog, rain attenuation priors
│   ├── optimizer.py       # Baselines (random, peak) vs greedy submodular + SA
│   ├── uncertainty.py     # Monte Carlo DEM σ_z + P50/P90 weather envelopes
│   ├── benchmark.py       # Python vs C++17 latency & parity check
│   └── visualize.py       # 8+ numbered figures (coverage, blind zones, Pareto, dual-modal)
├── cpp/
│   ├── CMakeLists.txt
│   └── src/netra_engine.cpp
├── tests/
│   └── test_pipeline.py
├── main.py
└── outputs/               # metrics.json, mission_report.md, numbered PNGs
```

## 9. Phase 2 Build Order (Fresh Chat)
1. **Day 1:** Scaffold repo, synthetic Gaussian-ridge DEM + `propagation.py` (Python reference radar + EO-IR models) + unit tests.
2. **Day 2:** `optimizer.py` (random / highest-peak / greedy submodular + SA) + `uncertainty.py` (`±σ_z` MC + `P50/P90`).
3. **Day 3:** Fetch real `30 m` public DEM tiles (`ladakh_ridge`, `arunachal_valley`) + `ERA5`/seasonal priors.
4. **Day 4:** Compiled **C++17** radial ray-march engine (`cpp/src/netra_engine.cpp`) + parity & speedup benchmark.
5. **Day 5:** `visualize.py` (8–10 crisp figures), `mission_report.md`, `Readme.md`, `ruff + pytest + ctest`.
6. **Day 6:** Push `human1sh/NETRA` to GitHub + build `site/projects/netra/index.html` (`RADAR-HSI` / `VARNA` 4-screen layout + 9 `rAF` animations) + wire **Defence Slot 3/4**.
