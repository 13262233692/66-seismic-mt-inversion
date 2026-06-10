import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from seismic_mt.sac_reader import SACFile, read_sac, write_sac
from seismic_mt.instrument_response import (
    PAZ,
    InstrumentResponse,
    apply_bandpass,
    remove_instrument_response,
    rotate_ne_to_rt,
)
from seismic_mt.greens_function import (
    GF_COMPONENTS,
    GreensFunctionDatabase,
    generate_synthetic_gf_database,
)
from seismic_mt.mt_inversion import (
    InversionConfig,
    MomentTensorInversion,
    MomentTensorResult,
    StationData,
    SolverMethod,
    RegularizationMethod,
    normalize_mt,
)
from seismic_mt.kernel import jit_normalize, jit_taper

logger = logging.getLogger(__name__)


@dataclass
class StationConfig:
    name: str
    network: str = ""
    sac_files: Dict[str, str] = field(default_factory=dict)
    azimuth_deg: float = 0.0
    distance_deg: float = 0.0
    instrument_response: Optional[InstrumentResponse] = None


@dataclass
class EngineConfig:
    event_depth_km: float = 10.0
    event_lat: float = 0.0
    event_lon: float = 0.0
    freq_min: float = 0.02
    freq_max: float = 0.1
    water_level: float = 0.01
    time_before: float = 5.0
    time_after: float = 35.0
    components: List[str] = field(default_factory=lambda: ["Z", "R", "T"])
    output_type: str = "DISP"
    solver: SolverMethod = SolverMethod.AUTO
    svd_cutoff: float = 1e-6
    regularization_param: float = 0.01
    regularization_method: RegularizationMethod = RegularizationMethod.GCV
    constrain_trace: bool = False
    taper_fraction: float = 0.05
    depth_search: bool = False
    depth_min: float = 1.0
    depth_max: float = 30.0
    depth_step: float = 1.0
    gf_db_path: Optional[str] = None
    gf_model: str = "iasp91"


class SeismicInversionEngine:

    def __init__(self, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        self._gf_db: Optional[GreensFunctionDatabase] = None
        self._stations: List[StationConfig] = []
        self._station_data: List[StationData] = []

    def load_greens_function_db(self, path: Optional[str] = None) -> None:
        if path is not None:
            self._gf_db = GreensFunctionDatabase.load(path)
            logger.info(f"Loaded Green's function database from {path}")
            return

        if self.config.gf_db_path is not None:
            self._gf_db = GreensFunctionDatabase.load(self.config.gf_db_path)
            logger.info(f"Loaded Green's function database from {self.config.gf_db_path}")
            return

        logger.info("Generating synthetic Green's function database...")
        depths = np.arange(1.0, 31.0, 2.0)
        distances = np.arange(0.5, 10.0, 0.5)
        self._gf_db = generate_synthetic_gf_database(
            depths=depths,
            distances=distances,
            model_name=self.config.gf_model,
        )
        logger.info(
            f"Generated synthetic GF database: {len(depths)} depths, "
            f"{len(distances)} distances"
        )

    def add_station(self, station: StationConfig) -> None:
        self._stations.append(station)

    def add_station_from_sac(
        self,
        name: str,
        z_file: Optional[str] = None,
        n_file: Optional[str] = None,
        e_file: Optional[str] = None,
        r_file: Optional[str] = None,
        t_file: Optional[str] = None,
        network: str = "",
        azimuth_deg: Optional[float] = None,
        distance_deg: Optional[float] = None,
        instrument_response: Optional[InstrumentResponse] = None,
    ) -> None:
        sac_files = {}
        if z_file is not None:
            sac_files["Z"] = z_file
        if r_file is not None:
            sac_files["R"] = r_file
        if t_file is not None:
            sac_files["T"] = t_file
        if n_file is not None:
            sac_files["N"] = n_file
        if e_file is not None:
            sac_files["E"] = e_file

        if azimuth_deg is None or distance_deg is None:
            first_sac = None
            for comp_path in sac_files.values():
                try:
                    first_sac = read_sac(comp_path)
                    break
                except Exception:
                    continue

            if first_sac is not None:
                if distance_deg is None:
                    distance_deg = first_sac.header.gcarc if first_sac.header.gcarc > -1000 else (
                        first_sac.header.dist / 111.19 if first_sac.header.dist > -1000 else 1.0
                    )
                if azimuth_deg is None:
                    azimuth_deg = first_sac.header.az if first_sac.header.az > -1000 else 0.0

        station = StationConfig(
            name=name,
            network=network,
            sac_files=sac_files,
            azimuth_deg=azimuth_deg or 0.0,
            distance_deg=distance_deg or 1.0,
            instrument_response=instrument_response,
        )
        self._stations.append(station)

    def _process_station(self, station: StationConfig) -> StationData:
        components: Dict[str, np.ndarray] = {}
        delta = 0.0
        t0 = 0.0
        baz = 0.0

        sac_data: Dict[str, SACFile] = {}
        for comp, filepath in station.sac_files.items():
            try:
                sac = read_sac(filepath)
                sac_data[comp] = sac
            except Exception as e:
                logger.warning(f"Failed to read {filepath}: {e}")
                continue

        if not sac_data:
            raise ValueError(f"No valid SAC files for station {station.name}")

        ref_sac = next(iter(sac_data.values()))
        delta = ref_sac.header.delta
        t0 = ref_sac.header.b
        baz = ref_sac.header.baz if ref_sac.header.baz > -1000 else station.azimuth_deg + 180.0

        for comp, sac in sac_data.items():
            data = sac.data.astype(np.float64)

            if station.instrument_response is not None:
                data = remove_instrument_response(
                    data=data,
                    delta=delta,
                    response=station.instrument_response,
                    water_level=self.config.water_level,
                    freq_min=self.config.freq_min,
                    freq_max=self.config.freq_max,
                    output=self.config.output_type,
                    taper_fraction=self.config.taper_fraction,
                )

            data = apply_bandpass(
                data=data,
                delta=delta,
                freq_min=self.config.freq_min,
                freq_max=self.config.freq_max,
            )

            data = jit_normalize(data)
            components[comp] = data

        if "N" in components and "E" in components:
            r, t = rotate_ne_to_rt(components["N"], components["E"], baz)
            components["R"] = r
            components["T"] = t
            del components["N"]
            del components["E"]

        return StationData(
            station_name=station.name,
            network=station.network,
            azimuth_deg=station.azimuth_deg,
            distance_deg=station.distance_deg,
            depth_km=self.config.event_depth_km,
            components=components,
            delta=delta,
            t0=t0,
        )

    def run(self) -> Union[MomentTensorResult, List[Tuple[float, MomentTensorResult]]]:
        if self._gf_db is None:
            self.load_greens_function_db()

        self._station_data = []
        for station in self._stations:
            try:
                sta_data = self._process_station(station)
                self._station_data.append(sta_data)
                logger.info(
                    f"Processed station {station.name}: "
                    f"dist={sta_data.distance_deg:.2f}°, "
                    f"az={sta_data.azimuth_deg:.1f}°, "
                    f"comps={list(sta_data.components.keys())}"
                )
            except Exception as e:
                logger.warning(f"Failed to process station {station.name}: {e}")
                continue

        if not self._station_data:
            raise ValueError("No valid station data available for inversion")

        inv_config = InversionConfig(
            depth_km=self.config.event_depth_km,
            time_before=self.config.time_before,
            time_after=self.config.time_after,
            freq_min=self.config.freq_min,
            freq_max=self.config.freq_max,
            water_level=self.config.water_level,
            components=self.config.components,
            solver=self.config.solver,
            svd_cutoff=self.config.svd_cutoff,
            regularization_param=self.config.regularization_param,
            regularization_method=self.config.regularization_method,
            constrain_trace=self.config.constrain_trace,
        )

        inverter = MomentTensorInversion(gf_db=self._gf_db, config=inv_config)

        if self.config.depth_search:
            depths = np.arange(
                self.config.depth_min,
                self.config.depth_max + self.config.depth_step,
                self.config.depth_step,
            )
            results = inverter.invert_depth_grid(self._station_data, depths)
            best = max(results, key=lambda x: x[1].variance_reduction)
            logger.info(
                f"Best depth: {best[0]:.1f} km, VR={best[1].variance_reduction:.1f}%"
            )
            return results
        else:
            result = inverter.invert(self._station_data)
            logger.info(
                f"Inversion complete: Mw={result.mw:.2f}, "
                f"VR={result.variance_reduction:.1f}%, "
                f"DC={result.dc_percentage:.1f}%, "
                f"CLVD={result.clvd_percentage:.1f}%, "
                f"ISO={result.iso_percentage:.1f}%"
            )
            return result

    def run_synthetic_test(
        self,
        true_mt: np.ndarray,
        n_stations: int = 5,
        depth_km: float = 10.0,
        noise_level: float = 0.01,
    ) -> MomentTensorResult:
        if self._gf_db is None:
            self.load_greens_function_db()

        station_data_list = []
        distances = np.linspace(1.0, 5.0, n_stations)
        azimuths = np.linspace(0, 360, n_stations, endpoint=False)

        for i in range(n_stations):
            dist = distances[i]
            az = azimuths[i]

            gf_traces = self._gf_db.get_greens_for_station(
                depth_km=depth_km,
                distance_deg=dist,
                azimuth_deg=az,
            )

            components: Dict[str, np.ndarray] = {}
            for comp in self.config.components:
                npts = self._gf_db.npts
                synthetic = np.zeros(npts, dtype=np.float64)
                for j, mt_comp in enumerate(["rr", "tt", "pp", "rt", "rp", "tp"]):
                    gf_key = f"{comp}_{mt_comp}"
                    if gf_key in gf_traces:
                        synthetic += true_mt[j] * gf_traces[gf_key]

                if noise_level > 0:
                    rng = np.random.default_rng(seed=42 + i)
                    noise = rng.normal(0, noise_level * np.std(synthetic), npts)
                    synthetic += noise

                components[comp] = jit_normalize(synthetic)

            sta_data = StationData(
                station_name=f"SYN{i:02d}",
                azimuth_deg=az,
                distance_deg=dist,
                depth_km=depth_km,
                components=components,
                delta=self._gf_db.delta,
            )
            station_data_list.append(sta_data)

        inv_config = InversionConfig(
            depth_km=depth_km,
            time_before=self.config.time_before,
            time_after=self.config.time_after,
            freq_min=self.config.freq_min,
            freq_max=self.config.freq_max,
            components=self.config.components,
            solver=self.config.solver,
            svd_cutoff=self.config.svd_cutoff,
            regularization_param=self.config.regularization_param,
            regularization_method=self.config.regularization_method,
            constrain_trace=self.config.constrain_trace,
        )

        inverter = MomentTensorInversion(gf_db=self._gf_db, config=inv_config)
        result = inverter.invert(station_data_list, depth_km=depth_km)

        true_norm = normalize_mt(true_mt)
        inv_norm = normalize_mt(result.mt)

        angle = np.degrees(np.arccos(
            np.clip(np.dot(true_norm, inv_norm) / (
                np.linalg.norm(true_norm) * np.linalg.norm(inv_norm) + 1e-30
            ), -1, 1)
        ))
        logger.info(f"Synthetic test — MT vector angle: {angle:.2f}°")

        return result
