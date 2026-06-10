import logging
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import lstsq, svd

from seismic_mt.greens_function import GreensFunctionDatabase, OBS_COMPONENTS, MT_COMPONENTS

logger = logging.getLogger(__name__)

MT_INDICES = ["Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"]


class SolverMethod(str, Enum):
    LSTSQ = "lstsq"
    TRUNCATED_SVD = "truncated_svd"
    TIKHONOV = "tikhonov"
    DAMPED_SVD = "damped_svd"
    AUTO = "auto"


class RegularizationMethod(str, Enum):
    MANUAL = "manual"
    L_CURVE = "l_curve"
    GCV = "gcv"
    GOLUB_KAHAN = "golub_kahan"


@dataclass
class StationData:
    station_name: str
    network: str = ""
    azimuth_deg: float = 0.0
    distance_deg: float = 0.0
    depth_km: float = 0.0
    components: Dict[str, np.ndarray] = field(default_factory=dict)
    delta: float = 0.0
    t0: float = 0.0


@dataclass
class MomentTensorResult:
    mt: np.ndarray = field(default_factory=lambda: np.zeros(6))
    mt_matrix: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    m0: float = 0.0
    mw: float = 0.0
    dc_percentage: float = 0.0
    clvd_percentage: float = 0.0
    iso_percentage: float = 0.0
    variance_reduction: float = 0.0
    strike1: float = 0.0
    dip1: float = 0.0
    rake1: float = 0.0
    strike2: float = 0.0
    dip2: float = 0.0
    rake2: float = 0.0
    ev_depth: float = 0.0
    condition_number: float = 0.0
    residual_norm: float = 0.0
    data_norm: float = 0.0
    solution_norm: float = 0.0
    synthetics: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)

    solver_method: str = ""
    regularization_param: float = 0.0
    regularization_method: str = ""
    effective_rank: int = 0
    singular_values: Optional[np.ndarray] = None
    n_singular_values_used: int = 0

    def to_dict(self) -> dict:
        return {
            "Mrr": self.mt[0], "Mtt": self.mt[1], "Mpp": self.mt[2],
            "Mrt": self.mt[3], "Mrp": self.mt[4], "Mtp": self.mt[5],
            "M0": self.m0, "Mw": self.mw,
            "DC%": self.dc_percentage, "CLVD%": self.clvd_percentage,
            "ISO%": self.iso_percentage,
            "VR": self.variance_reduction,
            "Strike1": self.strike1, "Dip1": self.dip1, "Rake1": self.rake1,
            "Strike2": self.strike2, "Dip2": self.dip2, "Rake2": self.rake2,
            "ConditionNumber": self.condition_number,
            "Solver": self.solver_method,
            "RegularizationParam": self.regularization_param,
            "RegularizationMethod": self.regularization_method,
            "EffectiveRank": self.effective_rank,
            "NSVUsed": self.n_singular_values_used,
        }


@dataclass
class InversionConfig:
    depth_km: float = 10.0
    time_before: float = 5.0
    time_after: float = 35.0
    freq_min: float = 0.02
    freq_max: float = 0.1
    water_level: float = 0.01
    components: List[str] = field(default_factory=lambda: ["Z", "R", "T"])
    constrain_trace: bool = False

    solver: SolverMethod = SolverMethod.AUTO
    max_condition: float = 1e10

    svd_cutoff: float = 1e-6
    svd_min_rank: int = 2

    regularization_param: float = 0.01
    regularization_weight_matrix: Optional[np.ndarray] = None
    regularization_method: RegularizationMethod = RegularizationMethod.GCV

    reg_param_min: float = 1e-8
    reg_param_max: float = 1e2
    reg_param_n_points: int = 100
    l_curve_corner_window: int = 5

    auto_switch_condition_threshold: float = 1e6
    auto_fallback_method: SolverMethod = SolverMethod.TIKHONOV


class MomentTensorInversion:

    def __init__(
        self,
        gf_db: GreensFunctionDatabase,
        config: Optional[InversionConfig] = None,
    ):
        self.gf_db = gf_db
        self.config = config or InversionConfig()

    def invert(
        self,
        stations: List[StationData],
        depth_km: Optional[float] = None,
    ) -> MomentTensorResult:
        depth = depth_km if depth_km is not None else self.config.depth_km

        G, d = self._build_linear_system(stations, depth)

        if self.config.constrain_trace:
            G, d = self._apply_trace_constraint(G, d)

        mt, solver_diag = self._solve(G, d)

        synthetics = self._compute_synthetics(stations, mt, depth)

        vr = self._compute_variance_reduction(stations, synthetics)

        cond = solver_diag.get("condition_number", 0.0)

        result = self._decompose_mt(mt, vr, cond, depth)

        result.solver_method = solver_diag.get("solver_method", "")
        result.regularization_param = solver_diag.get("regularization_param", 0.0)
        result.regularization_method = solver_diag.get("regularization_method", "")
        result.effective_rank = solver_diag.get("effective_rank", 0)
        result.singular_values = solver_diag.get("s", None)
        result.n_singular_values_used = solver_diag.get("n_singular_values_used", 0)
        result.residual_norm = solver_diag.get("residual_norm", 0.0)
        result.solution_norm = solver_diag.get("solution_norm", 0.0)
        result.data_norm = float(np.linalg.norm(d))

        result.synthetics = synthetics

        return result

    def invert_depth_grid(
        self,
        stations: List[StationData],
        depths: np.ndarray,
    ) -> List[Tuple[float, MomentTensorResult]]:
        results = []
        for depth in depths:
            try:
                result = self.invert(stations, depth_km=depth)
                results.append((depth, result))
            except Exception:
                continue
        return results

    def _build_linear_system(
        self,
        stations: List[StationData],
        depth_km: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rows_G = []
        rows_d = []

        for sta in stations:
            try:
                gf_traces = self.gf_db.get_greens_for_station(
                    depth_km=depth_km,
                    distance_deg=sta.distance_deg,
                    azimuth_deg=sta.azimuth_deg,
                )
            except (ValueError, KeyError):
                continue

            for comp in self.config.components:
                if comp not in sta.components:
                    continue

                obs_data = sta.components[comp].astype(np.float64)
                n_obs = len(obs_data)

                col_blocks = []
                for mt_comp in MT_COMPONENTS:
                    gf_key = f"{comp}_{mt_comp}"
                    if gf_key not in gf_traces:
                        col_blocks.append(np.zeros(n_obs, dtype=np.float64))
                        continue

                    gf_trace = gf_traces[gf_key].astype(np.float64)

                    if len(gf_trace) >= n_obs:
                        col_blocks.append(gf_trace[:n_obs])
                    else:
                        padded = np.zeros(n_obs, dtype=np.float64)
                        padded[:len(gf_trace)] = gf_trace
                        col_blocks.append(padded)

                G_block = np.column_stack(col_blocks)
                rows_G.append(G_block)
                rows_d.append(obs_data)

        if not rows_G:
            raise ValueError("No valid station-component pairs for inversion")

        G = np.vstack(rows_G)
        d = np.concatenate(rows_d)

        return G, d

    def _apply_trace_constraint(
        self,
        G: np.ndarray,
        d: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        constraint = np.zeros((1, 6))
        constraint[0, 0] = 1.0
        constraint[0, 1] = 1.0
        constraint[0, 2] = 1.0
        constraint_val = np.array([0.0])

        G_constrained = np.vstack([G, constraint])
        d_constrained = np.concatenate([d, constraint_val])
        return G_constrained, d_constrained

    def _solve(self, G: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, dict]:
        U, s, Vt = svd(G, full_matrices=False)
        Ut_d = U.T @ d

        s_max = s[0] if len(s) > 0 else 1.0
        s_min = s[-1] if len(s) > 0 else 0.0
        cond = s_max / s_min if s_min > 0 else float("inf")

        diag = {
            "U": U,
            "s": s,
            "Vt": Vt,
            "Ut_d": Ut_d,
            "condition_number": cond,
            "solver_method": "",
            "regularization_param": 0.0,
            "regularization_method": "",
            "effective_rank": len(s),
            "n_singular_values_used": len(s),
            "solution_norm": 0.0,
            "residual_norm": 0.0,
        }

        method = self.config.solver
        if method == SolverMethod.AUTO:
            method = self._auto_select_solver(cond, s)

        if method == SolverMethod.LSTSQ:
            mt, residual_norm = self._solve_lstsq(G, d)
            diag["solver_method"] = "lstsq"
            diag["solution_norm"] = float(np.linalg.norm(mt))
            diag["residual_norm"] = float(residual_norm) if residual_norm is not None else float(np.linalg.norm(d - G @ mt))

        elif method == SolverMethod.TRUNCATED_SVD:
            mt, n_used = self._solve_truncated_svd(U, s, Vt, Ut_d)
            diag["solver_method"] = "truncated_svd"
            diag["n_singular_values_used"] = n_used
            diag["effective_rank"] = n_used
            diag["solution_norm"] = float(np.linalg.norm(mt))
            diag["residual_norm"] = float(np.linalg.norm(d - G @ mt))

        elif method == SolverMethod.TIKHONOV:
            mt, reg_param = self._solve_tikhonov(U, s, Vt, Ut_d, G, d)
            diag["solver_method"] = "tikhonov"
            diag["regularization_param"] = float(reg_param)
            diag["regularization_method"] = self.config.regularization_method.value
            diag["solution_norm"] = float(np.linalg.norm(mt))
            diag["residual_norm"] = float(np.linalg.norm(d - G @ mt))

        elif method == SolverMethod.DAMPED_SVD:
            mt, reg_param = self._solve_damped_svd(U, s, Vt, Ut_d)
            diag["solver_method"] = "damped_svd"
            diag["regularization_param"] = float(reg_param)
            diag["regularization_method"] = self.config.regularization_method.value
            diag["solution_norm"] = float(np.linalg.norm(mt))
            diag["residual_norm"] = float(np.linalg.norm(d - G @ mt))

        else:
            mt, _ = self._solve_lstsq(G, d)
            diag["solver_method"] = "lstsq_fallback"
            diag["solution_norm"] = float(np.linalg.norm(mt))
            diag["residual_norm"] = float(np.linalg.norm(d - G @ mt))

        if np.any(np.isnan(mt)) or np.any(np.isinf(mt)):
            logger.warning(
                f"Solution contains NaN/Inf with {diag['solver_method']}, "
                f"falling back to damped SVD"
            )
            mt, reg_param = self._solve_damped_svd(U, s, Vt, Ut_d, force_large=True)
            diag["solver_method"] = "damped_svd_emergency"
            diag["regularization_param"] = float(reg_param)
            diag["solution_norm"] = float(np.linalg.norm(mt))
            diag["residual_norm"] = float(np.linalg.norm(d - G @ mt)) if G.shape[1] == len(mt) else 0.0

        if np.any(np.isnan(mt)) or np.any(np.isinf(mt)):
            logger.error("Solution still has NaN/Inf after emergency fallback, returning zeros")
            mt = np.zeros(G.shape[1] if G.ndim == 2 else 6)
            diag["solver_method"] = "zero_fallback"
            diag["solution_norm"] = 0.0

        return mt, diag

    def _auto_select_solver(self, cond: float, s: np.ndarray) -> SolverMethod:
        if cond < self.config.auto_switch_condition_threshold:
            return SolverMethod.LSTSQ
        elif cond < self.config.max_condition:
            return SolverMethod.TRUNCATED_SVD
        else:
            return self.config.auto_fallback_method

    def _solve_lstsq(self, G: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, Optional[float]]:
        try:
            mt, residuals, rank, sv = lstsq(G, d, lapack_driver="gelsy")
            residual_norm = float(np.sqrt(residuals[0])) if len(residuals) > 0 else None
            return mt, residual_norm
        except (np.linalg.LinAlgError, ValueError) as e:
            logger.warning(f"lstsq failed: {e}, falling back to SVD")
            U, s, Vt = svd(G, full_matrices=False)
            Ut_d = U.T @ d
            mt, _ = self._solve_damped_svd(U, s, Vt, Ut_d, force_large=True)
            return mt, None

    def _solve_truncated_svd(
        self,
        U: np.ndarray,
        s: np.ndarray,
        Vt: np.ndarray,
        Ut_d: np.ndarray,
    ) -> Tuple[np.ndarray, int]:
        s_max = s[0] if len(s) > 0 else 1.0
        threshold = s_max * self.config.svd_cutoff

        keep = s > threshold
        n_keep = int(np.sum(keep))
        min_rank = max(1, self.config.svd_min_rank)
        if n_keep < min_rank:
            n_keep = min_rank
            keep = np.zeros_like(s, dtype=bool)
            keep[:n_keep] = True

        s_kept = s[keep]
        U_kept = U[:, keep]
        Vt_kept = Vt[keep, :]
        Ut_d_kept = Ut_d[keep]

        s_inv = 1.0 / s_kept
        mt = Vt_kept.T @ (s_inv * Ut_d_kept)

        return mt, n_keep

    def _solve_tikhonov(
        self,
        U: np.ndarray,
        s: np.ndarray,
        Vt: np.ndarray,
        Ut_d: np.ndarray,
        G: np.ndarray,
        d: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        reg_method = self.config.regularization_method

        if reg_method == RegularizationMethod.MANUAL:
            reg_param = self.config.regularization_param
        elif reg_method == RegularizationMethod.GCV:
            reg_param = self._gcv_optimize(U, s, Vt, Ut_d)
        elif reg_method == RegularizationMethod.L_CURVE:
            reg_param = self._l_curve_optimize(U, s, Vt, Ut_d)
        elif reg_method == RegularizationMethod.GOLUB_KAHAN:
            reg_param = self._golub_kahan_bidiag(G, d)
        else:
            reg_param = self.config.regularization_param

        W = self.config.regularization_weight_matrix
        if W is None:
            mt = self._tikhonov_from_svd(U, s, Vt, Ut_d, reg_param)
        else:
            mt = self._tikhonov_general_form(G, d, reg_param, W)

        return mt, reg_param

    def _tikhonov_from_svd(
        self,
        U: np.ndarray,
        s: np.ndarray,
        Vt: np.ndarray,
        Ut_d: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        s_filter = s / (s ** 2 + alpha ** 2)
        mt = Vt.T @ (s_filter * Ut_d)
        return mt

    def _tikhonov_general_form(
        self,
        G: np.ndarray,
        d: np.ndarray,
        alpha: float,
        W: np.ndarray,
    ) -> np.ndarray:
        n = G.shape[1]
        if W.ndim == 1:
            W_mat = np.diag(W)
        else:
            W_mat = W

        GtG = G.T @ G
        Gtd = G.T @ d
        WtW = W_mat.T @ W_mat

        lhs = GtG + alpha ** 2 * WtW
        try:
            mt = np.linalg.solve(lhs, Gtd)
        except np.linalg.LinAlgError:
            mt = np.linalg.lstsq(lhs, Gtd, rcond=None)[0]
        return mt

    def _gcv_function(self, alpha: float, U: np.ndarray, s: np.ndarray, Ut_d: np.ndarray) -> float:
        n = U.shape[0]
        filter_factors = s ** 2 / (s ** 2 + alpha ** 2)
        residual = (1.0 - filter_factors) * Ut_d
        residual_norm_sq = np.sum(residual ** 2)
        trace_influence = np.sum(1.0 - filter_factors)
        gcv = residual_norm_sq / (trace_influence ** 2 + 1e-30)
        return gcv

    def _gcv_optimize(self, U: np.ndarray, s: np.ndarray, Vt: np.ndarray, Ut_d: np.ndarray) -> float:
        s_max = s[0] if len(s) > 0 else 1.0
        if s_max <= 0:
            return self.config.regularization_param

        alpha_min = self.config.reg_param_min * s_max
        alpha_max = self.config.reg_param_max * s_max

        alpha_min = max(alpha_min, 1e-30 * s_max)
        alpha_max = max(alpha_max, alpha_min * 10.0)

        try:
            log_min = np.log10(alpha_min)
            log_max = np.log10(alpha_max)
            n_points = self.config.reg_param_n_points

            alphas = np.logspace(log_min, log_max, n_points)
            gcv_vals = np.array([self._gcv_function(a, U, s, Ut_d) for a in alphas])

            valid = np.isfinite(gcv_vals)
            if not np.any(valid):
                return self.config.regularization_param * s_max

            best_idx = int(np.argmin(np.where(valid, gcv_vals, np.inf)))

            if best_idx > 0 and best_idx < len(alphas) - 1:
                lo = np.log10(alphas[best_idx - 1])
                hi = np.log10(alphas[best_idx + 1])
                fine_alphas = np.logspace(lo, hi, n_points // 2)
                fine_gcv = np.array([self._gcv_function(a, U, s, Ut_d) for a in fine_alphas])
                fine_valid = np.isfinite(fine_gcv)
                if np.any(fine_valid):
                    best_fine_idx = int(np.argmin(np.where(fine_valid, fine_gcv, np.inf)))
                    alpha_opt = fine_alphas[best_fine_idx]
                else:
                    alpha_opt = alphas[best_idx]
            else:
                alpha_opt = alphas[best_idx]
        except Exception as e:
            logger.warning(f"GCV optimization failed: {e}, using default")
            alpha_opt = self.config.regularization_param * s_max

        return alpha_opt

    def _l_curve_function(self, alpha: float, U: np.ndarray, s: np.ndarray, Ut_d: np.ndarray) -> Tuple[float, float]:
        filter_factors = s / (s ** 2 + alpha ** 2)
        residual = (1.0 - s * filter_factors) * Ut_d
        residual_norm = np.sqrt(np.sum(residual ** 2))

        solution = filter_factors * Ut_d
        solution_norm = np.sqrt(np.sum(solution ** 2))

        return residual_norm, solution_norm

    def _l_curve_optimize(self, U: np.ndarray, s: np.ndarray, Vt: np.ndarray, Ut_d: np.ndarray) -> float:
        s_max = s[0] if len(s) > 0 else 1.0
        if s_max <= 0:
            return self.config.regularization_param

        alpha_min = self.config.reg_param_min * s_max
        alpha_max = self.config.reg_param_max * s_max

        alpha_min = max(alpha_min, 1e-30 * s_max)
        alpha_max = max(alpha_max, alpha_min * 10.0)

        log_min = np.log10(alpha_min)
        log_max = np.log10(alpha_max)
        alphas = np.logspace(log_min, log_max, self.config.reg_param_n_points)

        rho = np.zeros(len(alphas))
        eta = np.zeros(len(alphas))

        for i, a in enumerate(alphas):
            r, e = self._l_curve_function(a, U, s, Ut_d)
            rho[i] = r
            eta[i] = e

        rho = np.maximum(rho, 1e-30)
        eta = np.maximum(eta, 1e-30)

        log_rho = np.log10(rho)
        log_eta = np.log10(eta)

        curvature = np.zeros(len(alphas))
        for i in range(1, len(alphas) - 1):
            window = self.config.l_curve_corner_window
            start = max(0, i - window)
            end = min(len(alphas), i + window + 1)

            p1 = np.array([log_rho[start], log_eta[start]])
            p2 = np.array([log_rho[i], log_eta[i]])
            p3 = np.array([log_rho[end - 1], log_eta[end - 1]])

            v1 = p2 - p1
            v2 = p3 - p2
            v1_norm = np.linalg.norm(v1)
            v2_norm = np.linalg.norm(v2)

            if v1_norm > 1e-30 and v2_norm > 1e-30:
                cos_ang = np.dot(v1, v2) / (v1_norm * v2_norm)
                curvature[i] = 1.0 - np.clip(cos_ang, -1, 1)
            else:
                curvature[i] = 0.0

        if len(curvature) > 2:
            best_idx = int(np.argmax(curvature[1:-1])) + 1
        else:
            best_idx = len(alphas) // 2
        return alphas[best_idx]

    def _golub_kahan_bidiag(self, G: np.ndarray, d: np.ndarray) -> float:
        try:
            from scipy.sparse.linalg import lsqr
            result = lsqr(G, d, damp=0.0, atol=1e-10, btol=1e-10, iter_lim=100)
            x0 = result[0]
            r0 = d - G @ x0
            beta0 = np.linalg.norm(r0)
        except Exception:
            beta0 = np.linalg.norm(d) * self.config.regularization_param

        return beta0 * self.config.regularization_param

    def _solve_damped_svd(
        self,
        U: np.ndarray,
        s: np.ndarray,
        Vt: np.ndarray,
        Ut_d: np.ndarray,
        force_large: bool = False,
    ) -> Tuple[np.ndarray, float]:
        s_max = s[0] if len(s) > 0 else 1.0
        if s_max <= 0:
            return np.zeros(Vt.shape[1]), 0.0

        if force_large:
            reg_param = s_max * 0.1
        else:
            reg_method = self.config.regularization_method
            if reg_method == RegularizationMethod.MANUAL:
                reg_param = self.config.regularization_param
            elif reg_method == RegularizationMethod.GCV:
                reg_param = self._gcv_optimize(U, s, Vt, Ut_d)
            elif reg_method == RegularizationMethod.L_CURVE:
                reg_param = self._l_curve_optimize(U, s, Vt, Ut_d)
            else:
                reg_param = self.config.regularization_param

        reg_param = max(reg_param, 1e-30 * s_max)
        s_safe = np.maximum(s, 1e-30 * s_max)
        s_damped = s / (s_safe ** 2 + reg_param ** 2)
        mt = Vt.T @ (s_damped * Ut_d)

        return mt, reg_param

    def _compute_synthetics(
        self,
        stations: List[StationData],
        mt: np.ndarray,
        depth_km: float,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        synthetics = {}

        for sta in stations:
            try:
                gf_traces = self.gf_db.get_greens_for_station(
                    depth_km=depth_km,
                    distance_deg=sta.distance_deg,
                    azimuth_deg=sta.azimuth_deg,
                )
            except (ValueError, KeyError):
                continue

            sta_synth = {}
            for comp in self.config.components:
                if comp not in sta.components:
                    continue

                n_obs = len(sta.components[comp])
                synthetic = np.zeros(n_obs, dtype=np.float64)

                for i, mt_comp in enumerate(MT_COMPONENTS):
                    gf_key = f"{comp}_{mt_comp}"
                    if gf_key not in gf_traces:
                        continue
                    synthetic += mt[i] * gf_traces[gf_key][:n_obs]

                sta_synth[comp] = synthetic

            synthetics[sta.station_name] = sta_synth

        return synthetics

    def _compute_variance_reduction(
        self,
        stations: List[StationData],
        synthetics: Dict[str, Dict[str, np.ndarray]],
    ) -> float:
        numerator = 0.0
        denominator = 0.0

        for sta in stations:
            if sta.station_name not in synthetics:
                continue
            sta_synth = synthetics[sta.station_name]

            for comp in self.config.components:
                if comp not in sta.components or comp not in sta_synth:
                    continue

                obs = sta.components[comp].astype(np.float64)
                syn = sta_synth[comp]

                min_len = min(len(obs), len(syn))
                obs = obs[:min_len]
                syn = syn[:min_len]

                residual = obs - syn
                numerator += np.dot(residual, residual)
                denominator += np.dot(obs, obs)

        if denominator == 0.0:
            return 0.0

        vr = (1.0 - numerator / denominator) * 100.0
        return max(vr, -999.0)

    def _decompose_mt(
        self,
        mt: np.ndarray,
        vr: float,
        cond: float,
        depth: float,
    ) -> MomentTensorResult:
        M = np.array([
            [mt[0], mt[3], mt[4]],
            [mt[3], mt[1], mt[5]],
            [mt[4], mt[5], mt[2]],
        ])

        trace = mt[0] + mt[1] + mt[2]
        iso = trace / 3.0
        M_iso = iso * np.eye(3)
        M_devi = M - M_iso

        m0_total = np.sqrt(0.5 * np.sum(mt ** 2))
        m0_iso = np.abs(trace) / np.sqrt(6.0)
        m0_devi = np.sqrt(0.5 * np.sum(np.array([
            mt[0] - iso, mt[1] - iso, mt[2] - iso,
            mt[3], mt[4], mt[5]
        ]) ** 2))

        if m0_total > 0:
            iso_pct = m0_iso / m0_total * 100.0
        else:
            iso_pct = 0.0

        if m0_devi > 1e-30:
            eigvals, eigvecs = np.linalg.eigh(M_devi)
            idx = np.argsort(eigvals)[::-1]
            eigvals = eigvals[idx]
            eigvecs = eigvecs[:, idx]

            e1, e2, e3 = eigvals[0], eigvals[1], eigvals[2]
            e_abs_max = max(np.abs(e1), np.abs(e3))
            if e_abs_max > 1e-30:
                epsilon = -e2 / e_abs_max
            else:
                epsilon = 0.0

            clvd_fraction = 2.0 * np.abs(epsilon) / (1.0 + 2.0 * np.abs(epsilon))
            dc_fraction = 1.0 / (1.0 + 2.0 * np.abs(epsilon))

            devi_pct = m0_devi / m0_total * 100.0 if m0_total > 0 else 0.0
            clvd_pct = devi_pct * clvd_fraction
            dc_pct = devi_pct * dc_fraction
        else:
            epsilon = 0.0
            dc_pct = 0.0
            clvd_pct = 0.0

        if m0_total > 0:
            mw = (2.0 / 3.0) * np.log10(m0_total) - 10.7
        else:
            mw = -999.0

        s1, d1, r1, s2, d2, r2 = _mt_to_focal_mechanism(mt)

        return MomentTensorResult(
            mt=mt,
            mt_matrix=M,
            m0=m0_total,
            mw=mw,
            dc_percentage=dc_pct,
            clvd_percentage=clvd_pct,
            iso_percentage=iso_pct,
            variance_reduction=vr,
            strike1=s1, dip1=d1, rake1=r1,
            strike2=s2, dip2=d2, rake2=r2,
            ev_depth=depth,
            condition_number=cond,
        )


def _mt_to_focal_mechanism(mt: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    M = np.array([
        [mt[0], mt[3], mt[4]],
        [mt[3], mt[1], mt[5]],
        [mt[4], mt[5], mt[2]],
    ])

    iso = (M[0, 0] + M[1, 1] + M[2, 2]) / 3.0
    M_devi = M - iso * np.eye(3)

    eigvals, eigvecs = np.linalg.eigh(M_devi)
    idx = np.argsort(np.abs(eigvals))[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    t_axis = eigvecs[:, 0]
    p_axis = eigvecs[:, 2]

    null_axis = np.cross(t_axis, p_axis)
    null_axis /= np.linalg.norm(null_axis) + 1e-30

    n1 = (t_axis + p_axis) / np.sqrt(2.0)
    n2 = (t_axis - p_axis) / np.sqrt(2.0)

    d1 = np.cross(null_axis, n1)
    d2 = np.cross(null_axis, n2)

    strike1, dip1, rake1 = _vec_to_sdr(n1, d1)
    strike2, dip2, rake2 = _vec_to_sdr(n2, d2)

    return strike1, dip1, rake1, strike2, dip2, rake2


def _vec_to_sdr(n: np.ndarray, d: np.ndarray) -> Tuple[float, float, float]:
    n_r, n_t, n_p = n[0], n[1], n[2]
    d_r, d_t, d_p = d[0], d[1], d[2]

    if np.abs(n_r) > 0.999:
        dip = 90.0
        strike = np.degrees(np.arctan2(n_p, n_t)) % 360.0
        rake = np.degrees(np.arctan2(-d_r, d_t * np.cos(np.radians(strike)) + d_p * np.sin(np.radians(strike))))
    else:
        dip = np.degrees(np.arccos(np.clip(-n_r, -1, 1)))
        strike = np.degrees(np.arctan2(-n_p, -n_t)) % 360.0
        sin_dip = np.sin(np.radians(dip))
        if sin_dip > 1e-6:
            rake = np.degrees(np.arctan2(d_r, -n_t * d_p + n_p * d_t))
        else:
            rake = 0.0

    return float(strike), float(dip), float(rake)


def normalize_mt(mt: np.ndarray) -> np.ndarray:
    m0 = np.sqrt(0.5 * np.sum(mt ** 2))
    if m0 > 0:
        return mt / m0
    return mt


def mt_to_clvd_dc_iso(mt: np.ndarray) -> Tuple[float, float, float]:
    trace = mt[0] + mt[1] + mt[2]
    iso = trace / 3.0
    mt_devi = mt.copy()
    mt_devi[0] -= iso
    mt_devi[1] -= iso
    mt_devi[2] -= iso

    M_devi = np.array([
        [mt_devi[0], mt_devi[3], mt_devi[4]],
        [mt_devi[3], mt_devi[1], mt_devi[5]],
        [mt_devi[4], mt_devi[5], mt_devi[2]],
    ])

    m0_total = np.sqrt(0.5 * np.sum(mt ** 2))
    m0_iso = np.abs(trace) / np.sqrt(6.0)
    m0_devi = np.sqrt(0.5 * np.sum(mt_devi ** 2))

    if m0_total > 0:
        iso_pct = m0_iso / m0_total * 100.0
    else:
        iso_pct = 0.0

    if m0_devi > 1e-30:
        eigvals = np.linalg.eigvalsh(M_devi)
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        e1, e2, e3 = eigvals[0], eigvals[1], eigvals[2]

        e_abs_max = max(np.abs(e1), np.abs(e3))
        if e_abs_max > 1e-30:
            epsilon = -e2 / e_abs_max
        else:
            epsilon = 0.0

        clvd_fraction = 2.0 * np.abs(epsilon) / (1.0 + 2.0 * np.abs(epsilon))
        dc_fraction = 1.0 / (1.0 + 2.0 * np.abs(epsilon))

        devi_pct = m0_devi / m0_total * 100.0 if m0_total > 0 else 0.0
        clvd_pct = devi_pct * clvd_fraction
        dc_pct = devi_pct * dc_fraction
    else:
        clvd_pct = 0.0
        dc_pct = 0.0

    return dc_pct, clvd_pct, iso_pct
