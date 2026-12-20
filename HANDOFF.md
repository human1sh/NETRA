# Session Handoff — Build `NETRA`, Inspect All 4 MoD PDFs & Pick Defence Slot 4/4

> *Created 2026-12-21 for a fresh implementation thread. Reference `@SPEC.md` and `@HANDOFF.md` at the start of the new chat.*

## 1. What Is Already Live & Pushed
| Lane | Project | Repo | Site / Status |
| :--- | :--- | :--- | :--- |
| **Defence (1/4)** | **RADAR-HSI** | `human1sh/RADAR-HSI` | Live (`v2.0`, `0.9685` AUC, `89.71×` C++17 CFAR) · Answers **DISC-X PS 6 (Navy NITIN)** & **PS 58 (DSA)** |
| **Defence (2/4)** | **VARNA** | `human1sh/VARNA` (`5ee880c`, **Public**) | Live on site (`ddbb7d2`, `cover-varna.jpg`, 9 `rAF` animations) · `0.9958` ACE AUC @ `10%` fill, `0.88×` EVT CFAR, `45`-band link · Answers **ADB PS 138** & **PS 110** |
| **Defence (3/4)** | **NETRA** *(scoped!)* | *Create `human1sh/NETRA`* | **`SPEC.md` ready** in `2_Projects/3_EO_Military/NETRA/` · Answers **DISC-X PS 59 (Defence Space Agency)** |
| **Defence (4/4)** | **TBD** | — | Select final Defence project after inspecting all 4 MoD PDFs below |
| **Civil (1–3/4)** | **VISTAR / SHVAAS / LUMEN** | Public (`SHVAAS` still private pending bg runs) | `SHVAAS` cover & main card image replaced (`009603e`, real NISAR InSAR blend — no longer uses TRINETRA's smoke art) |
| **Civil (4/4)** | **TRINETRA** | Local | Queued (`4.68M` CPCB rows + fire/plume PINN) |

## 2. All 4 Official MoD / iDEX Defence PDFs in `/home/maverick/Downloads/`
1. `/home/maverick/Downloads/ADB Compendium of Problem Definition Statements -Volume 4- - 2019 (1).pdf` (`7.4M`)
2. `/home/maverick/Downloads/ARMY-DESIGN-COMPENDIUM-2025-BSI.pdf` (`42M` — note: contains scanned ADB Vol IV 2019 pages, PS `1–130` index + PS `131–150` full briefs)
3. `/home/maverick/Downloads/Compendium-Future-Core-Technologies-Problem-Statements.pdf` (`15M` — note: contains **iDEX DISC-X**, 63 problem statements across Army, Navy, IAF, ICG, AVNL, GIL, HAL, IOL, BEL, MDL, BDL, GRSE, BEML, DSA, BRO)
4. `/home/maverick/Downloads/DISC-10-PS_Final_18.8.23-UPLOAD.pdf` (`1.1M` — **not yet inspected in previous thread!** Check for any extra/updated PS items)

## 3. Immediate Tasks for the New Chat
1. **Code, test, benchmark & finish `NETRA`** following `@SPEC.md`:
   - Python reference propagation (`4/3` Earth radar LOS/SNR + EO-IR viewshed/extinction) + `ERA5`/seasonal priors + `±σ_z` Monte Carlo uncertainty.
   - Multi-sensor optimizer (random vs highest-peak vs greedy submodular + SA).
   - Compiled **C++17** radial ray-march kernel (`ctest` + parity check + speedup benchmark).
   - Generate 8–10 crisp diagnostic figures, `outputs/mission_report.md`, `Readme.md`, `ruff check . && pytest -v`.
   - Push public repo **`human1sh/NETRA`** (ensure raw DEM/data files stay in `.gitignore`).
   - Build **`site/projects/netra/index.html`** matching `RADAR-HSI` / `VARNA` (4 discrete screens + `cover-netra.jpg` + 9 live `rAF` animations + `node --check`) and wire into **Defence Slot 3/4** in `site/index.html`.
2. **Audit `DISC-10-PS_Final_18.8.23-UPLOAD.pdf` + `ADB Compendium ... (1).pdf`** (the 2 files not read in the previous chat) for any missed high-value problem statements.
3. **Select Defence Slot 4/4** (aim: real Indian MoD problem, satellite-anchored + ground/sensor fusion, zero CV bloat, complements `RADAR-HSI` + `VARNA` + `NETRA`):
   - **Option A — `AAKASH-MET` (`DISC-X PS 9`, Indian Air Force Dte of Ops Met):** `INSAT-3DR` + `ERA5` + real Indian `METAR` stations → 3–6 hr thunderstorm & gale-force wind nowcasting (*completes Navy + Army + Air Force + DSA!*).
   - **Option B — `SAGAR-DRIFT` (`DISC-X PS 21`, Indian Coast Guard):** Monte Carlo Lagrangian drift + `ERA5` winds + ocean currents + AIS → `POC` search-area planning (India's `SAROPS`).
   - **Option C — `IOL-NUC` (`DISC-X PS 38`, India Optel Ltd):** Raw cooled thermal FPA calibration, bad-pixel repair & C++17 enhancement (non-satellite detector physics).
   - **Option D — `AERIAL-TRACK` (`ADB PS 131/132/138`, Army Infantry/Artillery):** Stabilized EO/IR multi-object tracking & low-FAR legacy camera AI monitor.
