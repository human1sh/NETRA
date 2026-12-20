# NETRA Mission Siting Report

*Unclassified multi-sensor radar + EO-IR siting evaluation (iDEX DISC-X PS 59 — Defence Space Agency).*  
*Primary coverage metric: fraction of priority area with `P_joint >= 0.80`.*

## 1. Multi-Sensor Placement Summary (Seasonal Degraded Envelopes)

| AOI | Data Source | Season (P90) | Random Mean | Highest-Peak | NETRA Optimized | Blind-Zone Drop vs Peak | Redundancy (≥2) | Dual-Modal |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ladakh High-Altitude Ridge | `copernicus_glo30` | Winter Snow/Wind (P90) | 19.0% | 18.8% | **47.7%** | **35.6%** | 12.9% | 0.2% |
| Arunachal Forested Valley | `copernicus_glo30` | Monsoon Fog/Cloud (P90) | 8.5% | 4.3% | **24.6%** | **21.2%** | 0.0% | 0.0% |

## 2. Clear (P50) vs Degraded (P90) & Monte Carlo Uncertainty (±σ_z + Weather)

| AOI | NETRA Clear (P50) | NETRA Degraded (P90) | MC Mean ± Std | MC P10–P90 | Peak MC P10–P90 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ladakh High-Altitude Ridge | 52.3% | 47.7% | 47.1% ± 0.8% | 45.9–47.9% | 17.3–19.6% |
| Arunachal Forested Valley | 37.3% | 24.6% | 24.5% ± 1.6% | 22.8–26.3% | 3.6–4.8% |

## 3. Compiled C++17 Engine Parity & Latency Benchmark

- **Full tile (`1000×1000` @ `30 m`, single-core CPU):** Python `530.7 ms` vs C++17 **`23.72 ms`** (best `23.35 ms`) → **`22.4×` speedup** (target `< 50 ms`).
- **EO-IR full tile (`1000×1000` @ `30 m`):** C++17 **`16.39 ms`**.
- **Planning grid (`200×200` @ `150 m`):** Python `70.98 ms` vs C++17 `0.89 ms` (`79.9×` speedup).
- **Numerical parity (Radar):** max `|ΔP_d| = 2.32e-06`, coverage diff `= 0.00e+00` (tolerance `<= 1e-4`).
- **Numerical parity (EO-IR):** max `|ΔP_d| = 5.96e-08`, coverage diff `= 0.00e+00`.

## 4. Key Findings

1. **Dead-zone-below-crest failure mode verified:** Naive highest-peak siting maximizes raw altitude but leaves steep lee/valley-floor shadows unmonitored right below the crests.
2. **Terrain-aware optimization reduces blind zones substantially:** Greedy submodular maximization with 1-swap refinement and simulated annealing places sensors on optimal flanking shoulders for complementary grazing sightlines.
3. **Modality complementarity under monsoon degradation:** In `arunachal_valley`, heavy monsoon fog/cloud collapses EO-IR visibility while X-band radar maintains wide-area coverage despite `ITU-R P.838` rain attenuation.
4. **Operational CPU speed:** The `O(R^2)` octant radial horizon-slope DP kernel in C++17 evaluates a full `30×30 km` (`1000×1000` @ `30 m`) candidate site in under `50 ms` on a single CPU core with exact Python parity.
