"""Multi-sensor placement baselines & greedy submodular + SA optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .atmosphere import AtmosphereState
from .dem import TerrainTile, compute_slope_deg
from .propagation import (
    ArrayEvaluation,
    EOIRParams,
    RadarParams,
    SensorSite,
    combine_site_probabilities,
    evaluate_eoir_site,
    evaluate_radar_site,
)


@dataclass
class CandidatePool:
    """Precomputed P_d maps for candidate sites to make optimization instantaneous."""

    coords: list[tuple[int, int]]  # (row, col)
    elevations: np.ndarray         # float32 (N_cand,)
    radar_pd: np.ndarray           # float32 (N_cand, N_pm) flattened over priority_mask
    eoir_pd: np.ndarray            # float32 (N_cand, N_pm) flattened over priority_mask
    pm_indices: tuple[np.ndarray, np.ndarray]
    grid_shape: tuple[int, int]
    resolution_m: float

    @property
    def n_candidates(self) -> int:
        return len(self.coords)

    def build_site_list(self, radar_idx: list[int], eoir_idx: list[int]) -> list[SensorSite]:
        sites: list[SensorSite] = []
        for i in radar_idx:
            r, c = self.coords[i]
            sites.append(SensorSite(row=r, col=c, kind="radar"))
        for i in eoir_idx:
            r, c = self.coords[i]
            sites.append(SensorSite(row=r, col=c, kind="eoir"))
        return sites


@dataclass
class OptimizationResult:
    """Output of a placement method."""

    method: str
    sites: list[SensorSite]
    evaluation: ArrayEvaluation
    history: list[dict[str, float]]
    radar_indices: list[int]
    eoir_indices: list[int]


def build_candidate_pool(
    tile: TerrainTile,
    atm: AtmosphereState,
    radar_params: RadarParams,
    eoir_params: EOIRParams,
    stride: int = 10,
    edge_margin_cells: int = 6,
    max_deployable_slope_deg: float | None = None,
) -> CandidatePool:
    """Sample feasible terrain sites and precompute radar/EO-IR P_d vectors."""
    h, w = tile.shape
    slope_deg = compute_slope_deg(tile.elevation_m, tile.resolution_m) if max_deployable_slope_deg is not None else None
    coords: list[tuple[int, int]] = []
    for r in range(edge_margin_cells, h - edge_margin_cells, stride):
        for c in range(edge_margin_cells, w - edge_margin_cells, stride):
            # Exclude open water cells as sensor tower sites
            if tile.landcover_code[r, c] == 80:
                continue
            # Exclude sheer inaccessible cliff faces if slope limit is active
            if slope_deg is not None and float(slope_deg[r, c]) > float(max_deployable_slope_deg):
                continue
            coords.append((r, c))

    pm_indices = np.nonzero(tile.priority_mask)
    n_pm = int(len(pm_indices[0]))
    n_c = len(coords)
    elevs = np.empty(n_c, dtype=np.float32)
    radar_pd = np.empty((n_c, n_pm), dtype=np.float32)
    eoir_pd = np.empty((n_c, n_pm), dtype=np.float32)

    for idx, (r, c) in enumerate(coords):
        elevs[idx] = tile.elevation_m[r, c]
        rs = SensorSite(row=r, col=c, kind="radar")
        es = SensorSite(row=r, col=c, kind="eoir")
        radar_pd[idx] = evaluate_radar_site(tile, rs, atm, radar_params)[pm_indices]
        eoir_pd[idx] = evaluate_eoir_site(tile, es, atm, eoir_params)[pm_indices]

    return CandidatePool(
        coords=coords,
        elevations=elevs,
        radar_pd=radar_pd,
        eoir_pd=eoir_pd,
        pm_indices=pm_indices,
        grid_shape=tile.shape,
        resolution_m=tile.resolution_m,
    )


def _dist_matrix_m(pool: CandidatePool) -> np.ndarray:
    arr = np.array(pool.coords, dtype=np.float64)
    dr = arr[:, 0:1] - arr[:, 0:1].T
    dc = arr[:, 1:2] - arr[:, 1:2].T
    return np.hypot(dr, dc) * pool.resolution_m


def _is_separated(cand: int, chosen: list[int], dmat: np.ndarray, min_sep_m: float) -> bool:
    return all(dmat[cand, j] >= min_sep_m for j in chosen)


def _score_selection(
    pool: CandidatePool,
    radar_idx: list[int],
    eoir_idx: list[int],
    coverage_threshold: float,
    dual_modal_weight: float = 0.0,
) -> tuple[float, float]:
    """Return (objective, coverage_frac) for a candidate placement."""
    n_pm = pool.radar_pd.shape[1]
    q_rad = np.ones(n_pm, dtype=np.float32)
    q_eoir = np.ones(n_pm, dtype=np.float32)
    for i in radar_idx:
        q_rad *= 1.0 - pool.radar_pd[i]
    for i in eoir_idx:
        q_eoir *= 1.0 - pool.eoir_pd[i]
    p_joint = 1.0 - (q_rad * q_eoir)
    cov = float(np.mean(p_joint >= coverage_threshold))
    mean_p = float(np.mean(p_joint))
    # Track-confirmation bonus: reward radar + LWIR overlap for cross-verified custody
    dual_bonus = 0.0
    if dual_modal_weight > 0.0 and radar_idx and eoir_idx:
        p_rad = 1.0 - q_rad
        p_eoir = 1.0 - q_eoir
        dual_bonus = float(dual_modal_weight) * float(np.mean(p_rad * p_eoir))
    obj = 0.70 * mean_p + 0.30 * cov + dual_bonus
    return obj, cov


def _eval_from_pool(
    pool: CandidatePool,
    radar_idx: list[int],
    eoir_idx: list[int],
    priority_mask: np.ndarray,
    coverage_threshold: float,
) -> ArrayEvaluation:
    pds: list[np.ndarray] = []
    kinds: list[str] = []
    for i in radar_idx:
        full = np.zeros(pool.grid_shape, dtype=np.float32)
        full[pool.pm_indices] = pool.radar_pd[i]
        pds.append(full)
        kinds.append("radar")
    for i in eoir_idx:
        full = np.zeros(pool.grid_shape, dtype=np.float32)
        full[pool.pm_indices] = pool.eoir_pd[i]
        pds.append(full)
        kinds.append("eoir")
    return combine_site_probabilities(pds, kinds, priority_mask, coverage_threshold)


def optimize_random_baseline(
    pool: CandidatePool,
    priority_mask: np.ndarray,
    n_radar: int,
    n_eoir: int,
    n_seeds: int = 20,
    min_sep_m: float = 1800.0,
    coverage_threshold: float = 0.80,
    seed: int = 42,
) -> tuple[OptimizationResult, dict[str, float]]:
    """Average over N random feasible placements; return median-scoring sample & stats."""
    dmat = _dist_matrix_m(pool)
    rng = np.random.default_rng(seed)
    all_runs: list[tuple[float, float, list[int], list[int], ArrayEvaluation]] = []

    for _ in range(n_seeds):
        perm = rng.permutation(pool.n_candidates)
        chosen: list[int] = []
        for idx in perm:
            if _is_separated(int(idx), chosen, dmat, min_sep_m):
                chosen.append(int(idx))
                if len(chosen) == n_radar + n_eoir:
                    break
        r_idx = chosen[:n_radar]
        e_idx = chosen[n_radar : n_radar + n_eoir]
        ev = _eval_from_pool(pool, r_idx, e_idx, priority_mask, coverage_threshold)
        all_runs.append((ev.coverage_frac, ev.blind_zone_frac, r_idx, e_idx, ev))

    covs = np.array([x[0] for x in all_runs], dtype=np.float64)
    blinds = np.array([x[1] for x in all_runs], dtype=np.float64)
    reds = np.array([x[4].redundancy_frac for x in all_runs], dtype=np.float64)
    divs = np.array([x[4].diversity_frac for x in all_runs], dtype=np.float64)

    # Pick representative run closest to median coverage
    med_cov = float(np.median(covs))
    rep_i = int(np.argmin(np.abs(covs - med_cov)))
    _, _, r_idx, e_idx, ev = all_runs[rep_i]

    stats = {
        "coverage_mean": float(np.mean(covs)),
        "coverage_std": float(np.std(covs)),
        "coverage_p10": float(np.percentile(covs, 10)),
        "coverage_p50": float(np.percentile(covs, 50)),
        "coverage_p90": float(np.percentile(covs, 90)),
        "blind_zone_mean": float(np.mean(blinds)),
        "redundancy_mean": float(np.mean(reds)),
        "diversity_mean": float(np.mean(divs)),
    }
    res = OptimizationResult(
        method="random",
        sites=pool.build_site_list(r_idx, e_idx),
        evaluation=ev,
        history=[],
        radar_indices=r_idx,
        eoir_indices=e_idx,
    )
    return res, stats


def optimize_highest_peak(
    pool: CandidatePool,
    priority_mask: np.ndarray,
    n_radar: int,
    n_eoir: int,
    min_sep_m: float = 1800.0,
    coverage_threshold: float = 0.80,
) -> OptimizationResult:
    """Naive baseline: place sensors at the highest-elevation separated peaks."""
    dmat = _dist_matrix_m(pool)
    order = np.argsort(-pool.elevations)
    chosen: list[int] = []
    for idx in order:
        if _is_separated(int(idx), chosen, dmat, min_sep_m):
            chosen.append(int(idx))
            if len(chosen) == n_radar + n_eoir:
                break
    r_idx = chosen[:n_radar]
    e_idx = chosen[n_radar : n_radar + n_eoir]
    ev = _eval_from_pool(pool, r_idx, e_idx, priority_mask, coverage_threshold)
    return OptimizationResult(
        method="highest_peak",
        sites=pool.build_site_list(r_idx, e_idx),
        evaluation=ev,
        history=[],
        radar_indices=r_idx,
        eoir_indices=e_idx,
    )


def optimize_netra(
    pool: CandidatePool,
    priority_mask: np.ndarray,
    n_radar: int,
    n_eoir: int,
    opt_cfg: dict[str, Any],
    coverage_threshold: float = 0.80,
    seed: int = 42,
) -> OptimizationResult:
    """Greedy submodular maximization + 1-swap local search + simulated annealing."""
    dmat = _dist_matrix_m(pool)
    min_sep_m = float(opt_cfg.get("min_site_separation_m", 1800.0))
    dual_w = float(opt_cfg.get("dual_modal_weight", 0.0))
    sa_iters = int(opt_cfg.get("sa_iterations", 120))
    sa_temp = float(opt_cfg.get("sa_temp_init", 0.015))
    sa_decay = float(opt_cfg.get("sa_temp_decay", 0.975))
    use_swap = bool(opt_cfg.get("use_local_swap", True))
    rng = np.random.default_rng(seed)

    r_idx: list[int] = []
    e_idx: list[int] = []
    history: list[dict[str, float]] = []

    # Phase A: Greedy submodular placement (place radars first for wide baseline, then EO-IR)
    step = 0
    for _ in range(n_radar):
        best_c, best_obj, best_cov = -1, -1.0, 0.0
        used = r_idx + e_idx
        for c in range(pool.n_candidates):
            if c in used or not _is_separated(c, used, dmat, min_sep_m):
                continue
            obj, cov = _score_selection(pool, r_idx + [c], e_idx, coverage_threshold, dual_w)
            if obj > best_obj:
                best_obj, best_cov, best_c = obj, cov, c
        if best_c >= 0:
            r_idx.append(best_c)
            step += 1
            history.append({"step": float(step), "phase": 0.0, "objective": best_obj, "coverage": best_cov})

    for _ in range(n_eoir):
        best_c, best_obj, best_cov = -1, -1.0, 0.0
        used = r_idx + e_idx
        for c in range(pool.n_candidates):
            if c in used or not _is_separated(c, used, dmat, min_sep_m):
                continue
            obj, cov = _score_selection(pool, r_idx, e_idx + [c], coverage_threshold, dual_w)
            if obj > best_obj:
                best_obj, best_cov, best_c = obj, cov, c
        if best_c >= 0:
            e_idx.append(best_c)
            step += 1
            history.append({"step": float(step), "phase": 0.0, "objective": best_obj, "coverage": best_cov})

    cur_obj, cur_cov = _score_selection(pool, r_idx, e_idx, coverage_threshold, dual_w)
    best_r, best_e = list(r_idx), list(e_idx)
    best_obj, best_cov = cur_obj, cur_cov

    # Phase B: Deterministic 1-swap local refinement
    if use_swap:
        improved = True
        pass_num = 0
        while improved and pass_num < 3:
            improved = False
            pass_num += 1
            for kind, lst in (("radar", r_idx), ("eoir", e_idx)):
                for slot in range(len(lst)):
                    others = [x for k, x in enumerate(lst) if k != slot]
                    all_others = others + (e_idx if kind == "radar" else r_idx)
                    orig = lst[slot]
                    slot_best = orig
                    slot_obj = cur_obj
                    slot_cov = cur_cov
                    for c in range(pool.n_candidates):
                        if c == orig or c in all_others or not _is_separated(c, all_others, dmat, min_sep_m):
                            continue
                        trial_r = (others + [c]) if kind == "radar" else r_idx
                        trial_e = e_idx if kind == "radar" else (others + [c])
                        obj, cov = _score_selection(pool, trial_r, trial_e, coverage_threshold, dual_w)
                        if obj > slot_obj + 1e-6:
                            slot_obj, slot_cov, slot_best = obj, cov, c
                    if slot_best != orig:
                        lst[slot] = slot_best
                        cur_obj, cur_cov = slot_obj, slot_cov
                        improved = True
                        step += 1
                        history.append({"step": float(step), "phase": 1.0, "objective": cur_obj, "coverage": cur_cov})
                        if cur_obj > best_obj:
                            best_r, best_e = list(r_idx), list(e_idx)
                            best_obj, best_cov = cur_obj, cur_cov

    # Phase C: Simulated annealing escape check
    temp = sa_temp
    total_slots = len(r_idx) + len(e_idx)
    if total_slots > 0 and sa_iters > 0:
        for _ in range(sa_iters):
            slot = int(rng.integers(0, total_slots))
            is_radar = slot < len(r_idx)
            s_idx = slot if is_radar else slot - len(r_idx)
            cand = int(rng.integers(0, pool.n_candidates))
            cur_lst = r_idx if is_radar else e_idx
            other_lst = e_idx if is_radar else r_idx
            others = [x for k, x in enumerate(cur_lst) if k != s_idx] + other_lst
            if cand in others or not _is_separated(cand, others, dmat, min_sep_m):
                temp *= sa_decay
                continue

            trial_r = list(r_idx)
            trial_e = list(e_idx)
            if is_radar:
                trial_r[s_idx] = cand
            else:
                trial_e[s_idx] = cand

            new_obj, new_cov = _score_selection(pool, trial_r, trial_e, coverage_threshold, dual_w)
            delta = new_obj - cur_obj
            if delta > 0.0 or (temp > 1e-8 and rng.random() < np.exp(delta / temp)):
                r_idx, e_idx = trial_r, trial_e
                cur_obj, cur_cov = new_obj, new_cov
                if cur_obj > best_obj:
                    best_r, best_e = list(r_idx), list(e_idx)
                    best_obj, best_cov = cur_obj, cur_cov
                    step += 1
                    history.append({"step": float(step), "phase": 2.0, "objective": best_obj, "coverage": best_cov})
            temp *= sa_decay

    ev = _eval_from_pool(pool, best_r, best_e, priority_mask, coverage_threshold)
    return OptimizationResult(
        method="netra",
        sites=pool.build_site_list(best_r, best_e),
        evaluation=ev,
        history=history,
        radar_indices=best_r,
        eoir_indices=best_e,
    )


def compute_budget_pareto(
    pool: CandidatePool,
    priority_mask: np.ndarray,
    opt_cfg: dict[str, Any],
    coverage_threshold: float = 0.80,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Sweep sensor budgets (K radars, M EO-IR) for Pareto cost-vs-coverage curve."""
    budgets = [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 2), (3, 3)]
    rows: list[dict[str, float]] = []
    for k_rad, m_eoir in budgets:
        res_netra = optimize_netra(
            pool,
            priority_mask,
            n_radar=k_rad,
            n_eoir=m_eoir,
            opt_cfg={**opt_cfg, "sa_iterations": 40, "use_local_swap": True},
            coverage_threshold=coverage_threshold,
            seed=seed,
        )
        res_peak = optimize_highest_peak(
            pool,
            priority_mask,
            n_radar=k_rad,
            n_eoir=m_eoir,
            min_sep_m=float(opt_cfg.get("min_site_separation_m", 1800.0)),
            coverage_threshold=coverage_threshold,
        )
        rows.append(
            {
                "n_radar": float(k_rad),
                "n_eoir": float(m_eoir),
                "total_sensors": float(k_rad + m_eoir),
                "netra_coverage": res_netra.evaluation.coverage_frac,
                "peak_coverage": res_peak.evaluation.coverage_frac,
                "netra_redundancy": res_netra.evaluation.redundancy_frac,
                "netra_diversity": res_netra.evaluation.diversity_frac,
            }
        )
    return rows
