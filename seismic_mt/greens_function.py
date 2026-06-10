import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import interp1d, RegularGridInterpolator

GF_COMPONENTS = ["Z_rr", "Z_tt", "Z_pp", "Z_rt", "Z_rp", "Z_tp",
                  "R_rr", "R_tt", "R_pp", "R_rt", "R_rp", "R_tp",
                  "T_rr", "T_tt", "T_pp", "T_rt", "T_rp", "T_tp"]

OBS_COMPONENTS = ["Z", "R", "T"]
MT_COMPONENTS = ["rr", "tt", "pp", "rt", "rp", "tp"]

GF_SHAPES = {
    "1D": ["ZDD", "ZEX", "ZSS", "ZDS", "ZCL", "RSS", "RDS", "RDD", "REX", "RCL", "TSS", "TDS"],
}


@dataclass
class GFNode:
    depth_km: float
    distance_deg: float
    traces: Dict[str, np.ndarray] = field(default_factory=dict)
    delta: float = 0.0
    npts: int = 0


@dataclass
class GreensFunctionDatabase:
    depths: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    distances: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    nodes: Dict[Tuple[float, float], GFNode] = field(default_factory=dict)
    delta: float = 0.0
    npts: int = 0
    model_name: str = ""

    def get_node(self, depth: float, distance: float) -> Optional[GFNode]:
        key = (depth, distance)
        return self.nodes.get(key)

    def get_greens_for_station(
        self,
        depth_km: float,
        distance_deg: float,
        azimuth_deg: float,
    ) -> Dict[str, np.ndarray]:
        if len(self.depths) == 0 or len(self.distances) == 0:
            raise ValueError("Green's function database is empty")

        exact_node = self.get_node(depth_km, distance_deg)
        if exact_node is not None:
            return self._apply_azimuth(exact_node.traces, azimuth_deg)

        return self._interpolate_greens(depth_km, distance_deg, azimuth_deg)

    def _apply_azimuth(
        self,
        traces: Dict[str, np.ndarray],
        az: float,
    ) -> Dict[str, np.ndarray]:
        az_rad = np.radians(az)
        cos_az = np.cos(az_rad)
        sin_az = np.sin(az_rad)
        cos_2az = np.cos(2.0 * az_rad)
        sin_2az = np.sin(2.0 * az_rad)

        result = {}

        result["Z_rr"] = traces["Z_rr"].copy()
        result["Z_tt"] = traces["Z_tt"] * cos_2az
        result["Z_pp"] = traces["Z_pp"] * cos_2az
        result["Z_rt"] = traces["Z_rt"] * cos_az
        result["Z_rp"] = traces["Z_rp"] * sin_az
        result["Z_tp"] = traces["Z_tp"] * sin_2az

        result["R_rr"] = traces["R_rr"].copy()
        result["R_tt"] = traces["R_tt"] * cos_2az
        result["R_pp"] = traces["R_pp"] * cos_2az
        result["R_rt"] = traces["R_rt"] * cos_az
        result["R_rp"] = traces["R_rp"] * sin_az
        result["R_tp"] = traces["R_tp"] * sin_2az

        result["T_rr"] = np.zeros_like(traces["T_rr"])
        result["T_tt"] = traces["T_tt"] * sin_2az
        result["T_pp"] = traces["T_pp"] * sin_2az
        result["T_rt"] = traces["T_rt"] * sin_az
        result["T_rp"] = traces["T_rp"] * cos_az
        result["T_tp"] = traces["T_tp"] * cos_2az

        return result

    def _interpolate_greens(
        self,
        depth_km: float,
        distance_deg: float,
        azimuth_deg: float,
    ) -> Dict[str, np.ndarray]:
        d_lo, d_hi = self._find_bracket(self.depths, depth_km)
        r_lo, r_hi = self._find_bracket(self.distances, distance_deg)

        nodes = {}
        for di in [d_lo, d_hi]:
            for ri in [r_lo, r_hi]:
                node = self.get_node(di, ri)
                if node is None:
                    raise ValueError(
                        f"Green's function node not found: depth={di}, distance={ri}"
                    )
                nodes[(di, ri)] = node

        wd = self._weight(depth_km, d_lo, d_hi)
        wr = self._weight(distance_deg, r_lo, r_hi)

        w00 = (1.0 - wd) * (1.0 - wr)
        w10 = wd * (1.0 - wr)
        w01 = (1.0 - wd) * wr
        w11 = wd * wr

        base_traces = nodes[(d_lo, r_lo)].traces
        interpolated = {}
        for key in GF_COMPONENTS:
            interpolated[key] = (
                w00 * nodes[(d_lo, r_lo)].traces[key]
                + w10 * nodes[(d_hi, r_lo)].traces[key]
                + w01 * nodes[(d_lo, r_hi)].traces[key]
                + w11 * nodes[(d_hi, r_hi)].traces[key]
            )

        return self._apply_azimuth(interpolated, azimuth_deg)

    @staticmethod
    def _find_bracket(arr: np.ndarray, val: float) -> Tuple[float, float]:
        if val <= arr[0]:
            return arr[0], arr[0]
        if val >= arr[-1]:
            return arr[-1], arr[-1]
        idx = np.searchsorted(arr, val)
        return arr[idx - 1], arr[idx]

    @staticmethod
    def _weight(val: float, lo: float, hi: float) -> float:
        if hi == lo:
            return 0.0
        return (val - lo) / (hi - lo)

    def save(self, directory: Union[str, Path]) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        meta = {
            "depths": self.depths.tolist(),
            "distances": self.distances.tolist(),
            "delta": self.delta,
            "npts": self.npts,
            "model_name": self.model_name,
        }
        with open(directory / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        for key, node in self.nodes.items():
            depth, dist = key
            fname = f"gf_{depth:.1f}km_{dist:.2f}deg.npz"
            np.savez_compressed(
                directory / fname,
                **node.traces,
                delta=np.array([node.delta]),
                npts=np.array([node.npts]),
                depth=np.array([depth]),
                distance=np.array([dist]),
            )

    @classmethod
    def load(cls, directory: Union[str, Path]) -> "GreensFunctionDatabase":
        directory = Path(directory)

        with open(directory / "metadata.json", "r") as f:
            meta = json.load(f)

        db = cls(
            depths=np.array(meta["depths"], dtype=np.float64),
            distances=np.array(meta["distances"], dtype=np.float64),
            delta=meta["delta"],
            npts=meta["npts"],
            model_name=meta.get("model_name", ""),
        )

        for npz_file in sorted(directory.glob("gf_*.npz")):
            data = dict(np.load(npz_file))
            depth = float(data.pop("depth")[0])
            dist = float(data.pop("distance")[0])
            node_delta = float(data.pop("delta")[0])
            node_npts = int(data.pop("npts")[0])

            node = GFNode(
                depth_km=depth,
                distance_deg=dist,
                traces={k: v for k, v in data.items()},
                delta=node_delta,
                npts=node_npts,
            )
            db.nodes[(depth, dist)] = node

        return db


def generate_synthetic_gf_database(
    depths: np.ndarray,
    distances: np.ndarray,
    delta: float = 0.1,
    npts: int = 2048,
    model_name: str = "synthetic_iasp91",
) -> GreensFunctionDatabase:
    db = GreensFunctionDatabase(
        depths=depths,
        distances=distances,
        delta=delta,
        npts=npts,
        model_name=model_name,
    )

    t = np.arange(npts) * delta
    f_p = 1.0
    f_s = 0.8

    for depth in depths:
        for dist in distances:
            dist_km = dist * 111.19
            v_p = 6.0
            v_s = 3.46
            t_p = dist_km / v_p
            t_s = dist_km / v_s

            traces = {}
            for obs in OBS_COMPONENTS:
                for mt_idx, mt_comp in enumerate(MT_COMPONENTS):
                    key = f"{obs}_{mt_comp}"

                    if obs == "T" and mt_comp in ("rr", "tt", "pp"):
                        traces[key] = np.zeros(npts, dtype=np.float64)
                        continue

                    if mt_comp == "rr":
                        amp = 1.0
                        freq = f_p
                        t_arr = t_p
                        phase = 0.0
                        decay_rate = 0.5
                    elif mt_comp == "tt":
                        amp = -0.5
                        freq = f_s
                        t_arr = t_s
                        phase = 0.0
                        decay_rate = 0.4
                    elif mt_comp == "pp":
                        amp = 0.5
                        freq = f_s * 1.1
                        t_arr = t_s * 0.95
                        phase = np.pi / 6.0
                        decay_rate = 0.6
                    elif mt_comp == "rt":
                        amp = 0.7
                        freq = f_s
                        t_arr = t_s
                        phase = 0.0
                        decay_rate = 0.5
                    elif mt_comp == "rp":
                        amp = 0.7
                        freq = f_s * 0.9
                        t_arr = t_s * 1.05
                        phase = np.pi / 4.0
                        decay_rate = 0.45
                    else:
                        amp = 0.6
                        freq = f_s * 0.85
                        t_arr = t_s * 1.1
                        phase = np.pi / 3.0
                        decay_rate = 0.55

                    if obs == "Z":
                        amp *= 0.8
                    elif obs == "T":
                        amp *= 0.5

                    depth_factor = np.exp(-depth / 30.0)
                    dist_factor = 1.0 / (1.0 + dist_km / 100.0)

                    wave = np.zeros(npts)
                    onset_idx = int(t_arr / delta)
                    if onset_idx < npts:
                        remaining = npts - onset_idx
                        decay = np.exp(-decay_rate * freq * t[:remaining])
                        wavelet = amp * depth_factor * dist_factor * decay * np.sin(
                            2.0 * np.pi * freq * t[:remaining] + phase
                        )
                        wave[onset_idx:] = wavelet

                    traces[key] = wave

            node = GFNode(
                depth_km=depth,
                distance_deg=dist,
                traces=traces,
                delta=delta,
                npts=npts,
            )
            db.nodes[(depth, dist)] = node

    return db
