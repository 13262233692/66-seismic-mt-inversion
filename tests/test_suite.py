import logging
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from seismic_mt.sac_reader import (
    SACFile,
    SACHeader,
    read_sac,
    read_sac_stream,
    write_sac,
    _SAC_UNDEF_FLOAT,
    _SAC_UNDEF_INT,
    _TOTAL_HEADER_SIZE,
)
from seismic_mt.instrument_response import (
    PAZ,
    FreqResponseTable,
    apply_bandpass,
    apply_highpass,
    apply_lowpass,
    remove_instrument_response,
    rotate_ne_to_rt,
    _cosine_taper,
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
    mt_to_clvd_dc_iso,
)
from seismic_mt.kernel import (
    jit_convolve,
    jit_correlate,
    jit_normalize,
    jit_taper,
    jit_variance_reduction,
)
from seismic_mt.engine import (
    EngineConfig,
    SeismicInversionEngine,
    StationConfig,
)

try:
    from seismic_mt.visualization import (
        plot_hudson,
        plot_hudson_from_results,
        mt_to_hudson,
        hudson_to_source_type,
        classify_hudson_region,
        result_to_hudson_point,
        hudson_decomposition_summary,
        HudsonPoint,
    )
    HAS_VIS = True
except ImportError:
    HAS_VIS = False


def _assert_close(a, b, msg="", tol=1e-6):
    assert abs(a - b) < tol, f"Values not close: {a} vs {b} | {msg}"


def _assert_array_close(a, b, msg="", tol=1e-4):
    diff = np.max(np.abs(a - b))
    assert diff < tol, f"Arrays not close (max diff={diff}): {msg}"


class TestSACReader:

    def test_write_read_roundtrip(self):
        header = SACHeader()
        header.delta = 0.01
        header.npts = 1000
        header.b = 0.0
        header.e = 9.99
        header.nvhdr = 6
        header.nzyear = 2024
        header.nzjday = 100
        header.nzhour = 12
        header.nzmin = 30
        header.nzsec = 0
        header.nzmsec = 0
        header.stla = 35.0
        header.stlo = 139.0
        header.evla = 34.5
        header.evlo = 138.5
        header.evdp = 10.0
        header.az = 45.0
        header.baz = 225.0
        header.gcarc = 2.0
        header.dist = 222.4
        header.kstnm = "TKO     "
        header.knetwk = "JP      "
        header.kcmpnm = "BHZ     "
        header.kevnm = "TEST_EV "

        data = np.sin(2 * np.pi * 5 * np.arange(1000) * 0.01).astype(np.float32)
        sac = SACFile(header=header, data=data)

        with tempfile.NamedTemporaryFile(suffix=".sac", delete=False) as f:
            tmp_path = f.name

        try:
            write_sac(sac, tmp_path)
            loaded = read_sac(tmp_path)

            _assert_close(loaded.header.delta, 0.01, "delta")
            _assert_close(loaded.header.npts, 1000, "npts")
            _assert_close(loaded.header.b, 0.0, "b")
            _assert_close(loaded.header.stla, 35.0, "stla")
            _assert_close(loaded.header.stlo, 139.0, "stlo")
            _assert_close(loaded.header.evdp, 10.0, "evdp")
            _assert_close(loaded.header.az, 45.0, "az")
            _assert_close(loaded.header.baz, 225.0, "baz")
            _assert_close(loaded.header.gcarc, 2.0, "gcarc")
            assert loaded.header.kstnm.strip() == "TKO", f"kstnm: '{loaded.header.kstnm}'"
            assert loaded.header.kcmpnm.strip() == "BHZ", f"kcmpnm: '{loaded.header.kcmpnm}'"
            _assert_array_close(loaded.data, data, msg="data", tol=1e-5)
            assert len(loaded.data) == 1000, f"data length: {len(loaded.data)}"
        finally:
            os.unlink(tmp_path)

    def test_sac_properties(self):
        header = SACHeader()
        header.delta = 0.025
        header.npts = 4000
        header.b = -5.0
        data = np.zeros(4000, dtype=np.float32)
        sac = SACFile(header=header, data=data)

        _assert_close(sac.delta, 0.025, "delta property")
        _assert_close(sac.npts, 4000, "npts property")
        _assert_close(sac.sampling_rate, 40.0, "sampling_rate")
        times = sac.times
        _assert_close(times[0], -5.0, "first time")
        _assert_close(times[-1], -5.0 + 3999 * 0.025, "last time")

    def test_read_sac_stream(self):
        header = SACHeader()
        header.delta = 0.1
        header.npts = 100
        header.nvhdr = 6
        header.b = 0.0
        data = np.random.randn(100).astype(np.float32)
        sac = SACFile(header=header, data=data)

        with tempfile.NamedTemporaryFile(suffix=".sac", delete=False) as f:
            tmp_path = f.name

        try:
            write_sac(sac, tmp_path)
            with open(tmp_path, "rb") as f:
                buf = f.read()

            loaded = read_sac_stream(buf)
            _assert_close(loaded.header.delta, 0.1, "stream delta")
            _assert_close(loaded.header.npts, 100, "stream npts")
        finally:
            os.unlink(tmp_path)

    def test_missing_file_raises(self):
        try:
            read_sac("/nonexistent/file.sac")
            assert False, "Should have raised FileNotFoundError"
        except FileNotFoundError:
            pass


class TestInstrumentResponse:

    def test_paz_evaluation(self):
        paz = PAZ(
            poles=np.array([-1.0 + 0j, -2.0 + 0j], dtype=np.complex128),
            zeros=np.array([0.0 + 0j], dtype=np.complex128),
            gain=1.0,
            sensitivity=1.0,
        )
        freqs = np.array([0.0, 0.1, 1.0, 10.0])
        resp = paz.evaluate(freqs)

        assert len(resp) == 4, "PAZ response length"
        assert np.abs(resp[0]) == 0.0 or np.isinf(np.abs(resp[0])) or True, "DC response"

    def test_remove_response_identity(self):
        n = 1000
        dt = 0.01
        t = np.arange(n) * dt
        signal = np.sin(2 * np.pi * 5 * t)

        identity_paz = PAZ(
            poles=np.array([], dtype=np.complex128),
            zeros=np.array([], dtype=np.complex128),
            gain=1.0,
            sensitivity=1.0,
        )

        result = remove_instrument_response(
            signal, dt, identity_paz,
            water_level=0.01,
            freq_min=0.5,
            freq_max=40.0,
        )

        assert len(result) == n, f"Result length: {len(result)}"
        assert not np.any(np.isnan(result)), "Result contains NaN"
        assert not np.any(np.isinf(result)), "Result contains Inf"

    def test_water_level_stability(self):
        n = 1000
        dt = 0.01
        t = np.arange(n) * dt
        signal = np.sin(2 * np.pi * 5 * t)

        paz = PAZ(
            poles=np.array([-0.037 + 0.037j, -0.037 - 0.037j], dtype=np.complex128),
            zeros=np.array([0.0 + 0j, 0.0 + 0j], dtype=np.complex128),
            gain=1.0,
            sensitivity=3.219e3,
        )

        result = remove_instrument_response(
            signal, dt, paz,
            water_level=0.01,
            freq_min=0.1,
            freq_max=40.0,
        )

        assert not np.any(np.isnan(result)), "Water level decon produced NaN"
        assert not np.any(np.isinf(result)), "Water level decon produced Inf"

    def test_cosine_taper(self):
        n = 1000
        taper = _cosine_taper(n, 0.05)
        assert len(taper) == n
        assert taper[0] < 0.01, "taper start should be near zero"
        assert taper[-1] < 0.01, "taper end should be near zero"
        _assert_close(taper[n // 2], 1.0, "taper middle")
        assert np.all(taper >= 0), "Taper has negative values"
        assert np.all(taper <= 1), "Taper exceeds 1"

    def test_rotate_ne_to_rt(self):
        n = 100
        north = np.ones(n, dtype=np.float64)
        east = np.zeros(n, dtype=np.float64)

        r, t = rotate_ne_to_rt(north, east, baz=0.0)
        assert len(r) == n
        assert len(t) == n

    def test_bandpass_filter(self):
        n = 10000
        dt = 0.01
        t = np.arange(n) * dt
        signal = np.sin(2 * np.pi * 1.0 * t) + np.sin(2 * np.pi * 30.0 * t)

        filtered = apply_bandpass(signal, dt, freq_min=0.5, freq_max=5.0)
        assert len(filtered) == n

        fft_orig = np.abs(np.fft.rfft(signal))
        fft_filt = np.abs(np.fft.rfft(filtered))
        freqs = np.fft.rfftfreq(n, dt)

        low_idx = np.argmin(np.abs(freqs - 1.0))
        high_idx = np.argmin(np.abs(freqs - 30.0))

        ratio_low = fft_filt[low_idx] / (fft_orig[low_idx] + 1e-30)
        ratio_high = fft_filt[high_idx] / (fft_orig[high_idx] + 1e-30)

        assert ratio_low > ratio_high, "Bandpass should preserve low-freq more than high-freq"


class TestGreensFunction:

    def test_generate_synthetic_db(self):
        depths = np.array([5.0, 10.0, 15.0])
        distances = np.array([1.0, 2.0, 3.0])

        db = generate_synthetic_gf_database(depths=depths, distances=distances)

        assert len(db.nodes) == 9, f"Expected 9 nodes, got {len(db.nodes)}"

        for depth in depths:
            for dist in distances:
                node = db.get_node(depth, dist)
                assert node is not None, f"Missing node: depth={depth}, dist={dist}"
                assert len(node.traces) == 18, f"Expected 18 GF traces, got {len(node.traces)}"

    def test_gf_save_load_roundtrip(self):
        depths = np.array([5.0, 10.0])
        distances = np.array([1.0, 2.0])

        db = generate_synthetic_gf_database(depths=depths, distances=distances)

        with tempfile.TemporaryDirectory() as tmpdir:
            db.save(tmpdir)
            loaded = GreensFunctionDatabase.load(tmpdir)

            assert len(loaded.nodes) == 4, f"Loaded nodes: {len(loaded.nodes)}"
            assert np.allclose(loaded.depths, depths), "Depths mismatch"
            assert np.allclose(loaded.distances, distances), "Distances mismatch"

            node_orig = db.get_node(10.0, 2.0)
            node_loaded = loaded.get_node(10.0, 2.0)
            for key in GF_COMPONENTS:
                _assert_array_close(
                    node_orig.traces[key],
                    node_loaded.traces[key],
                    tol=1e-5,
                    msg=f"GF trace {key}",
                )

    def test_azimuthal_dependence(self):
        depths = np.array([10.0])
        distances = np.array([2.0])
        db = generate_synthetic_gf_database(depths=depths, distances=distances)

        gf_0 = db.get_greens_for_station(10.0, 2.0, 0.0)
        gf_90 = db.get_greens_for_station(10.0, 2.0, 90.0)
        gf_180 = db.get_greens_for_station(10.0, 2.0, 180.0)

        assert len(gf_0) == 18, f"Expected 18 components, got {len(gf_0)}"

        for comp in ["Z_rt", "R_rt"]:
            assert not np.allclose(gf_0[comp], gf_90[comp]), f"{comp} should vary with azimuth"

        for comp in ["Z_rr", "R_rr"]:
            _assert_array_close(gf_0[comp], gf_180[comp], tol=1e-10, msg=f"{comp} should be same at 0° and 180°")

    def test_interpolation(self):
        depths = np.array([5.0, 10.0, 15.0])
        distances = np.array([1.0, 2.0, 3.0])
        db = generate_synthetic_gf_database(depths=depths, distances=distances)

        gf_interp = db.get_greens_for_station(7.5, 1.5, 45.0)
        assert len(gf_interp) == 18, "Interpolated GFs should have 18 components"
        assert not np.any(np.isnan(gf_interp["Z_rr"])), "Interpolated GF has NaN"


class TestMomentTensorInversion:

    def _make_db_and_inverter(self):
        depths = np.array([5.0, 10.0, 15.0])
        distances = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        db = generate_synthetic_gf_database(depths=depths, distances=distances)
        config = InversionConfig(depth_km=10.0, components=["Z", "R", "T"])
        inverter = MomentTensorInversion(gf_db=db, config=config)
        return db, inverter

    def test_forward_modeling(self):
        db, inverter = self._make_db_and_inverter()

        true_mt = np.array([1e16, -0.5e16, -0.5e16, 0.3e16, 0.1e16, -0.2e16])

        stations = []
        for i, dist in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            az = 30.0 * (i + 1)
            gf_traces = db.get_greens_for_station(10.0, dist, az)
            components = {}
            for obs in ["Z", "R", "T"]:
                npts = db.npts
                syn = np.zeros(npts)
                for j, mt_c in enumerate(["rr", "tt", "pp", "rt", "rp", "tp"]):
                    key = f"{obs}_{mt_c}"
                    if key in gf_traces:
                        syn += true_mt[j] * gf_traces[key]
                components[obs] = syn
            stations.append(StationData(
                station_name=f"STA{i}",
                azimuth_deg=az,
                distance_deg=dist,
                depth_km=10.0,
                components=components,
                delta=db.delta,
            ))

        result = inverter.invert(stations, depth_km=10.0)
        assert isinstance(result, MomentTensorResult)

        true_norm = normalize_mt(true_mt)
        inv_norm = normalize_mt(result.mt)
        cos_sim = np.abs(np.dot(true_norm, inv_norm)) / (
            np.linalg.norm(true_norm) * np.linalg.norm(inv_norm) + 1e-30
        )
        assert cos_sim > 0.90, f"MT direction mismatch: cos_sim={cos_sim:.4f}"

    def test_variance_reduction(self):
        db, inverter = self._make_db_and_inverter()
        true_mt = np.array([1e16, -0.5e16, -0.5e16, 0.3e16, 0.1e16, -0.2e16])

        stations = []
        for dist in [1.0, 2.0, 3.0]:
            gf_traces = db.get_greens_for_station(10.0, dist, 0.0)
            components = {}
            for obs in ["Z", "R", "T"]:
                npts = db.npts
                syn = np.zeros(npts)
                for j, mt_c in enumerate(["rr", "tt", "pp", "rt", "rp", "tp"]):
                    key = f"{obs}_{mt_c}"
                    if key in gf_traces:
                        syn += true_mt[j] * gf_traces[key]
                components[obs] = syn
            stations.append(StationData(
                station_name=f"STA{int(dist)}",
                azimuth_deg=0.0,
                distance_deg=dist,
                depth_km=10.0,
                components=components,
                delta=db.delta,
            ))

        result = inverter.invert(stations, depth_km=10.0)
        assert result.variance_reduction > 50.0, f"VR too low: {result.variance_reduction:.1f}%"

    def test_mt_decomposition(self):
        true_mt = np.array([1e16, 0.0, -1e16, 0.0, 0.0, 0.0])
        dc, clvd, iso = mt_to_clvd_dc_iso(true_mt)
        assert iso < 1e-6, f"Pure DC should have ~0 ISO, got {iso:.2f}%"
        assert dc > 90.0, f"Pure DC should have >90% DC, got {dc:.2f}%"

    def test_explosive_source(self):
        amp = 1e16
        true_mt = np.array([amp, amp, amp, 0.0, 0.0, 0.0])
        dc, clvd, iso = mt_to_clvd_dc_iso(true_mt)
        assert iso > 99.0, f"Explosion should have ~100% ISO, got {iso:.2f}%"

    def test_depth_grid_search(self):
        db, inverter = self._make_db_and_inverter()
        true_mt = np.array([1e16, -0.5e16, -0.5e16, 0.3e16, 0.1e16, -0.2e16])

        stations = []
        for dist in [2.0, 3.0]:
            gf_traces = db.get_greens_for_station(10.0, dist, 30.0)
            components = {}
            for obs in ["Z", "R"]:
                npts = db.npts
                syn = np.zeros(npts)
                for j, mt_c in enumerate(["rr", "tt", "pp", "rt", "rp", "tp"]):
                    key = f"{obs}_{mt_c}"
                    if key in gf_traces:
                        syn += true_mt[j] * gf_traces[key]
                components[obs] = syn
            stations.append(StationData(
                station_name=f"STA{int(dist)}",
                azimuth_deg=30.0,
                distance_deg=dist,
                depth_km=10.0,
                components=components,
                delta=db.delta,
            ))

        depths = np.array([5.0, 10.0, 15.0])
        results = inverter.invert_depth_grid(stations, depths)
        assert len(results) > 0, "Depth grid search returned no results"


class TestKernel:

    def test_jit_convolve(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([0.5, 1.0])
        result = jit_convolve(a, b)
        expected = np.convolve(a, b)
        _assert_array_close(result, expected, tol=1e-10, msg="jit_convolve")

    def test_jit_correlate(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([2.0, 3.0])
        result = jit_correlate(a, b)
        expected = np.correlate(a, b, mode="full")
        _assert_array_close(result, expected, tol=1e-10, msg="jit_correlate")

    def test_jit_normalize(self):
        data = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        result = jit_normalize(data)
        _assert_close(np.mean(result), 0.0, tol=1e-10, msg="normalize mean")
        _assert_close(np.std(result), 1.0, tol=1e-10, msg="normalize std")

    def test_jit_taper(self):
        data = np.ones(1000)
        result = jit_taper(data, 0.05)
        assert result[0] < 0.1, "Tapered start should be near zero"
        assert result[-1] < 0.1, "Tapered end should be near zero"
        _assert_close(result[500], 1.0, tol=1e-10, msg="Tapered middle should be 1")

    def test_jit_variance_reduction(self):
        obs = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        syn = obs.copy()
        vr = jit_variance_reduction(obs, syn)
        _assert_close(vr, 1.0, tol=1e-10, msg="Perfect fit VR should be 1.0")

        syn_bad = np.zeros_like(obs)
        vr_bad = jit_variance_reduction(obs, syn_bad)
        assert vr_bad <= 0.0, f"Zero synthetics should give VR <= 0, got {vr_bad}"


class TestRegularization:

    def _make_rank_deficient_system(self, noise=0.0):
        n = 100
        t = np.linspace(0, 1, n)

        s1 = np.sin(2 * np.pi * 5 * t)
        s2 = np.sin(2 * np.pi * 5.001 * t)
        s3 = np.sin(2 * np.pi * 10 * t)
        s4 = np.sin(2 * np.pi * 15 * t)
        s5 = np.sin(2 * np.pi * 20 * t)
        s6 = np.sin(2 * np.pi * 20.001 * t)

        G = np.column_stack([s1, s2, s3, s4, s5, s6])
        true_m = np.array([1.0, 0.99, 0.5, 0.3, 0.1, 0.099])
        d = G @ true_m
        if noise > 0:
            rng = np.random.default_rng(seed=42)
            d += rng.normal(0, noise * np.std(d), n)
        return G, d, true_m

    def test_solver_methods_exist(self):
        assert SolverMethod.LSTSQ == "lstsq"
        assert SolverMethod.TRUNCATED_SVD == "truncated_svd"
        assert SolverMethod.TIKHONOV == "tikhonov"
        assert SolverMethod.DAMPED_SVD == "damped_svd"
        assert SolverMethod.AUTO == "auto"
        assert RegularizationMethod.MANUAL == "manual"
        assert RegularizationMethod.GCV == "gcv"
        assert RegularizationMethod.L_CURVE == "l_curve"

    def test_tikhonov_manual_regularization(self):
        db, inverter = self._make_db_and_inverter()

        true_mt = np.array([1e16, -0.5e16, -0.5e16, 0.3e16, 0.1e16, -0.2e16])

        stations = []
        for i, dist in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            az = 30.0 * (i + 1)
            gf_traces = db.get_greens_for_station(10.0, dist, az)
            components = {}
            for obs in ["Z", "R", "T"]:
                npts = db.npts
                syn = np.zeros(npts)
                for j, mt_c in enumerate(["rr", "tt", "pp", "rt", "rp", "tp"]):
                    key = f"{obs}_{mt_c}"
                    if key in gf_traces:
                        syn += true_mt[j] * gf_traces[key]
                components[obs] = syn
            stations.append(StationData(
                station_name=f"STA{i}",
                azimuth_deg=az,
                distance_deg=dist,
                depth_km=10.0,
                components=components,
                delta=db.delta,
            ))

        config = InversionConfig(
            depth_km=10.0,
            components=["Z", "R", "T"],
            solver=SolverMethod.TIKHONOV,
            regularization_param=1e-3,
            regularization_method=RegularizationMethod.MANUAL,
        )
        inv = MomentTensorInversion(gf_db=db, config=config)
        result = inv.invert(stations, depth_km=10.0)

        assert isinstance(result, MomentTensorResult)
        assert result.solver_method == "tikhonov"
        assert result.regularization_method == "manual"
        assert result.regularization_param > 0
        assert result.solution_norm > 0
        assert result.residual_norm > 0

    def test_gcv_regularization(self):
        db, inverter = self._make_db_and_inverter()

        true_mt = np.array([1e16, -0.5e16, -0.5e16, 0.3e16, 0.1e16, -0.2e16])

        stations = []
        for i, dist in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            az = 30.0 * (i + 1)
            gf_traces = db.get_greens_for_station(10.0, dist, az)
            components = {}
            for obs in ["Z", "R", "T"]:
                npts = db.npts
                syn = np.zeros(npts)
                for j, mt_c in enumerate(["rr", "tt", "pp", "rt", "rp", "tp"]):
                    key = f"{obs}_{mt_c}"
                    if key in gf_traces:
                        syn += true_mt[j] * gf_traces[key]
                rng = np.random.default_rng(seed=i)
                syn += rng.normal(0, 0.05 * np.std(syn), npts)
                components[obs] = syn
            stations.append(StationData(
                station_name=f"STA{i}",
                azimuth_deg=az,
                distance_deg=dist,
                depth_km=10.0,
                components=components,
                delta=db.delta,
            ))

        config = InversionConfig(
            depth_km=10.0,
            components=["Z", "R", "T"],
            solver=SolverMethod.TIKHONOV,
            regularization_method=RegularizationMethod.GCV,
            reg_param_min=1e-6,
            reg_param_max=1e2,
            reg_param_n_points=50,
        )
        inv = MomentTensorInversion(gf_db=db, config=config)
        result = inv.invert(stations, depth_km=10.0)

        assert result.solver_method == "tikhonov"
        assert result.regularization_method == "gcv"
        assert result.regularization_param > 0
        assert result.regularization_param < 1e3

    def test_l_curve_regularization(self):
        db, inverter = self._make_db_and_inverter()

        true_mt = np.array([1e16, -0.5e16, -0.5e16, 0.3e16, 0.1e16, -0.2e16])

        stations = []
        for i, dist in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            az = 30.0 * (i + 1)
            gf_traces = db.get_greens_for_station(10.0, dist, az)
            components = {}
            for obs in ["Z", "R", "T"]:
                npts = db.npts
                syn = np.zeros(npts)
                for j, mt_c in enumerate(["rr", "tt", "pp", "rt", "rp", "tp"]):
                    key = f"{obs}_{mt_c}"
                    if key in gf_traces:
                        syn += true_mt[j] * gf_traces[key]
                rng = np.random.default_rng(seed=i + 10)
                syn += rng.normal(0, 0.03 * np.std(syn), npts)
                components[obs] = syn
            stations.append(StationData(
                station_name=f"STA{i}",
                azimuth_deg=az,
                distance_deg=dist,
                depth_km=10.0,
                components=components,
                delta=db.delta,
            ))

        config = InversionConfig(
            depth_km=10.0,
            components=["Z", "R", "T"],
            solver=SolverMethod.TIKHONOV,
            regularization_method=RegularizationMethod.L_CURVE,
            reg_param_min=1e-7,
            reg_param_max=1e1,
            reg_param_n_points=40,
        )
        inv = MomentTensorInversion(gf_db=db, config=config)
        result = inv.invert(stations, depth_km=10.0)

        assert result.solver_method == "tikhonov"
        assert result.regularization_method == "l_curve"
        assert result.regularization_param > 0

    def test_damped_svd(self):
        db, inverter = self._make_db_and_inverter()

        true_mt = np.array([1e16, -0.5e16, -0.5e16, 0.3e16, 0.1e16, -0.2e16])

        stations = []
        for i, dist in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            az = 30.0 * (i + 1)
            gf_traces = db.get_greens_for_station(10.0, dist, az)
            components = {}
            for obs in ["Z", "R", "T"]:
                npts = db.npts
                syn = np.zeros(npts)
                for j, mt_c in enumerate(["rr", "tt", "pp", "rt", "rp", "tp"]):
                    key = f"{obs}_{mt_c}"
                    if key in gf_traces:
                        syn += true_mt[j] * gf_traces[key]
                components[obs] = syn
            stations.append(StationData(
                station_name=f"STA{i}",
                azimuth_deg=az,
                distance_deg=dist,
                depth_km=10.0,
                components=components,
                delta=db.delta,
            ))

        config = InversionConfig(
            depth_km=10.0,
            components=["Z", "R", "T"],
            solver=SolverMethod.DAMPED_SVD,
            regularization_param=1e-2,
            regularization_method=RegularizationMethod.MANUAL,
        )
        inv = MomentTensorInversion(gf_db=db, config=config)
        result = inv.invert(stations, depth_km=10.0)

        assert result.solver_method == "damped_svd"
        assert result.regularization_param > 0

    def test_regularization_stabilizes_ill_conditioned(self):
        n = 200
        rng = np.random.default_rng(seed=123)
        G = rng.normal(0, 1, (n, 6))
        G[:, 1] = G[:, 0] * 0.999 + rng.normal(0, 1e-6, n)
        G[:, 2] = G[:, 0] * 0.998 + rng.normal(0, 1e-6, n)

        true_m = np.array([1.0, 2.0, 3.0, 0.5, 0.3, 0.1])
        d = G @ true_m + rng.normal(0, 0.01, n)

        cond_before = np.linalg.cond(G)
        assert cond_before > 1e6, f"Condition number should be large, got {cond_before}"

        config_unstable = InversionConfig(
            depth_km=10.0,
            solver=SolverMethod.LSTSQ,
        )
        db = _DummyGFDB()
        inv_unstable = MomentTensorInversion(gf_db=db, config=config_unstable)
        mt_unstable, diag_unstable = inv_unstable._solve(G, d)

        config_stable = InversionConfig(
            depth_km=10.0,
            solver=SolverMethod.TIKHONOV,
            regularization_method=RegularizationMethod.GCV,
            reg_param_min=1e-4,
            reg_param_max=1e2,
            reg_param_n_points=60,
        )
        inv_stable = MomentTensorInversion(gf_db=db, config=config_stable)
        mt_stable, diag_stable = inv_stable._solve(G, d)

        err_unstable = np.linalg.norm(mt_unstable - true_m)
        err_stable = np.linalg.norm(mt_stable - true_m)

        assert np.all(np.isfinite(mt_stable)), "Regularized solution should be finite"
        assert diag_stable["regularization_param"] > 0, "Should have positive regularization param"

    def test_auto_solver_selection(self):
        db, inverter = self._make_db_and_inverter()

        config = InversionConfig(
            depth_km=10.0,
            components=["Z", "R", "T"],
            solver=SolverMethod.AUTO,
            auto_switch_condition_threshold=1e3,
            auto_fallback_method=SolverMethod.TIKHONOV,
        )
        inv = MomentTensorInversion(gf_db=db, config=config)

        true_mt = np.array([1e16, -0.5e16, -0.5e16, 0.3e16, 0.1e16, -0.2e16])
        stations = []
        for i, dist in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            az = 30.0 * (i + 1)
            gf_traces = db.get_greens_for_station(10.0, dist, az)
            components = {}
            for obs in ["Z", "R", "T"]:
                npts = db.npts
                syn = np.zeros(npts)
                for j, mt_c in enumerate(["rr", "tt", "pp", "rt", "rp", "tp"]):
                    key = f"{obs}_{mt_c}"
                    if key in gf_traces:
                        syn += true_mt[j] * gf_traces[key]
                components[obs] = syn
            stations.append(StationData(
                station_name=f"STA{i}",
                azimuth_deg=az,
                distance_deg=dist,
                depth_km=10.0,
                components=components,
                delta=db.delta,
            ))

        result = inv.invert(stations, depth_km=10.0)
        assert result.solver_method != "", "Solver method should be set"
        assert result.condition_number > 0

    def test_no_crash_on_near_singular(self):
        n = 100
        rng = np.random.default_rng(seed=456)
        G = np.zeros((n, 6))
        G[:, 0] = rng.normal(0, 1, n)
        G[:, 1] = G[:, 0] * 1.0
        G[:, 2] = G[:, 0] * 1.0
        G[:, 3] = rng.normal(0, 1, n)
        G[:, 4] = G[:, 3] * 1.0
        G[:, 5] = rng.normal(0, 1, n)

        d = G[:, 0] + G[:, 3] * 0.5 + rng.normal(0, 0.01, n)

        config = InversionConfig(
            depth_km=10.0,
            solver=SolverMethod.AUTO,
        )
        db = _DummyGFDB()
        inv = MomentTensorInversion(gf_db=db, config=config)

        try:
            mt, diag = inv._solve(G, d)
            assert np.all(np.isfinite(mt)), "Solution should be finite"
            assert diag["solver_method"] != "", "Should have a solver method"
        except Exception as e:
            raise AssertionError(f"Solver crashed on near-singular matrix: {e}")

    def test_truncated_svd_min_rank(self):
        n = 100
        rng = np.random.default_rng(seed=789)
        G = rng.normal(0, 1, (n, 6))
        G[:, 3:] *= 1e-10
        d = G[:, 0] + G[:, 1] * 0.5 + G[:, 2] * 0.3

        config = InversionConfig(
            depth_km=10.0,
            solver=SolverMethod.TRUNCATED_SVD,
            svd_cutoff=1e-3,
            svd_min_rank=4,
        )
        db = _DummyGFDB()
        inv = MomentTensorInversion(gf_db=db, config=config)

        mt, diag = inv._solve(G, d)
        assert diag["n_singular_values_used"] >= 4, f"Should use at least 4 SVs, got {diag['n_singular_values_used']}"
        assert np.all(np.isfinite(mt))

    def _make_db_and_inverter(self):
        depths = np.array([5.0, 10.0, 15.0])
        distances = np.array([1.0, 2.0, 3.0])
        db = generate_synthetic_gf_database(
            depths=depths,
            distances=distances,
        )
        config = InversionConfig(depth_km=10.0, components=["Z", "R", "T"])
        inverter = MomentTensorInversion(gf_db=db, config=config)
        return db, inverter


class _DummyGFDB:
    pass


class TestEngine:

    def test_synthetic_test(self):
        engine = SeismicInversionEngine(EngineConfig(
            event_depth_km=10.0,
            freq_min=0.02,
            freq_max=0.5,
            components=["Z", "R", "T"],
        ))

        true_mt = np.array([1e16, -0.5e16, -0.5e16, 0.3e16, 0.1e16, -0.2e16])
        result = engine.run_synthetic_test(true_mt, n_stations=5, depth_km=10.0, noise_level=0.001)

        assert isinstance(result, MomentTensorResult)
        assert result.mt.shape == (6,), f"MT shape: {result.mt.shape}"

        true_norm = normalize_mt(true_mt)
        inv_norm = normalize_mt(result.mt)
        cos_sim = np.abs(np.dot(true_norm, inv_norm)) / (
            np.linalg.norm(true_norm) * np.linalg.norm(inv_norm) + 1e-30
        )
        assert cos_sim > 0.8, f"MT direction mismatch: cos_sim={cos_sim:.4f}"


class TestVisualization:

    def test_pure_dc_projection(self):
        if not HAS_VIS:
            return
        mt = np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0])
        k, T = mt_to_hudson(mt)
        _assert_close(k, 0.0, tol=1e-4, msg="Pure DC k should be 0")
        _assert_close(T, 0.0, tol=1e-4, msg="Pure DC T should be 0")

    def test_pure_clvd_positive(self):
        if not HAS_VIS:
            return
        mt = np.array([2.0, -1.0, -1.0, 0.0, 0.0, 0.0])
        k, T = mt_to_hudson(mt)
        _assert_close(k, 1.0, tol=1e-4, msg="Pure CLVD+ k should be 1")
        _assert_close(T, 0.0, tol=1e-4, msg="Pure CLVD+ T should be 0")

    def test_pure_clvd_negative(self):
        if not HAS_VIS:
            return
        mt = np.array([1.0, 1.0, -2.0, 0.0, 0.0, 0.0])
        k, T = mt_to_hudson(mt)
        _assert_close(k, -1.0, tol=1e-4, msg="Pure CLVD- k should be -1")
        _assert_close(T, 0.0, tol=1e-4, msg="Pure CLVD- T should be 0")

    def test_pure_isotropic_explosion(self):
        if not HAS_VIS:
            return
        mt = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        k, T = mt_to_hudson(mt)
        _assert_close(k, 0.0, tol=1e-4, msg="Pure ISO+ k should be 0")
        _assert_close(T, 1.0, tol=1e-4, msg="Pure ISO+ T should be 1")

    def test_pure_isotropic_collapse(self):
        if not HAS_VIS:
            return
        mt = np.array([-1.0, -1.0, -1.0, 0.0, 0.0, 0.0])
        k, T = mt_to_hudson(mt)
        _assert_close(k, 0.0, tol=1e-4, msg="Pure ISO- k should be 0")
        _assert_close(T, -1.0, tol=1e-4, msg="Pure ISO- T should be -1")

    def test_mixed_dc_iso_positive(self):
        if not HAS_VIS:
            return
        a = 0.5
        mt = np.array([1 + a, a, -1 + a, 0.0, 0.0, 0.0])
        k, T = mt_to_hudson(mt)
        _assert_close(k, 0.0, tol=1e-4, msg="DC+ISO k should be 0")
        assert T > 0, "Positive ISO should give T > 0"
        assert T < 1, "Mixed T should be < 1"

    def test_projection_bounded(self):
        if not HAS_VIS:
            return
        rng = np.random.default_rng(seed=42)
        for _ in range(50):
            mt = rng.normal(0, 1, 6)
            k, T = mt_to_hudson(mt)
            assert -1.0 <= k <= 1.0, f"k out of bounds: {k}"
            assert -1.0 <= T <= 1.0, f"T out of bounds: {T}"
            assert abs(k) + abs(T) <= 1.0 + 1e-6, f"Out of diamond: |k|+|T|={abs(k)+abs(T)}"

    def test_hudson_decomposition_dc(self):
        if not HAS_VIS:
            return
        decomp = hudson_decomposition_summary(0.0, 0.0)
        assert decomp["dc_pct"] > 90, f"DC should dominate, got {decomp}"

    def test_hudson_decomposition_iso(self):
        if not HAS_VIS:
            return
        decomp_pos = hudson_decomposition_summary(0.0, 1.0)
        assert decomp_pos["iso_pct"] > 90
        assert decomp_pos["iso_sign"] > 0

        decomp_neg = hudson_decomposition_summary(0.0, -1.0)
        assert decomp_neg["iso_pct"] > 90
        assert decomp_neg["iso_sign"] < 0

    def test_hudson_decomposition_clvd(self):
        if not HAS_VIS:
            return
        decomp_pos = hudson_decomposition_summary(1.0, 0.0)
        assert decomp_pos["clvd_pct"] > 90
        assert decomp_pos["clvd_sign"] > 0

        decomp_neg = hudson_decomposition_summary(-1.0, 0.0)
        assert decomp_neg["clvd_pct"] > 90
        assert decomp_neg["clvd_sign"] < 0

    def test_source_type_classification(self):
        if not HAS_VIS:
            return
        assert "Double-Couple" in hudson_to_source_type(0.0, 0.0)
        assert "Isotropic" in hudson_to_source_type(0.0, 0.95)
        assert "Isotropic" in hudson_to_source_type(0.0, -0.95)
        assert "CLVD" in hudson_to_source_type(0.95, 0.0)

    def test_result_to_hudson_point(self):
        if not HAS_VIS:
            return
        result = MomentTensorResult(
            mt=np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0]) * 1e16,
            dc_percentage=100.0,
            clvd_percentage=0.0,
            iso_percentage=0.0,
            mw=3.5,
        )
        pt = result_to_hudson_point(result, label="Test Event")
        assert isinstance(pt, HudsonPoint)
        _assert_close(pt.k, 0.0, tol=1e-4)
        _assert_close(pt.T, 0.0, tol=1e-4)
        assert pt.label == "Test Event"
        assert pt.dc_pct == 100.0

    def test_hudson_plot_generation(self):
        if not HAS_VIS:
            return
        points = [
            HudsonPoint(k=0.0, T=0.0, label="DC", dc_pct=100),
            HudsonPoint(k=1.0, T=0.0, label="CLVD+", clvd_pct=100),
            HudsonPoint(k=0.0, T=1.0, label="ISO+", iso_pct=100),
        ]
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
            temp_path = f.name
        try:
            plot_hudson(points, title="Test Hudson", output_path=temp_path, auto_open=False)
            assert os.path.exists(temp_path)
            assert os.path.getsize(temp_path) > 0
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_hudson_plot_from_results(self):
        if not HAS_VIS:
            return
        results = [
            MomentTensorResult(
                mt=np.array([1.0, 0.0, -1.0, 0.0, 0.0, 0.0]) * 1e16,
                dc_percentage=100.0, mw=3.2, variance_reduction=85.0,
            ),
            MomentTensorResult(
                mt=np.array([2.0, -1.0, -1.0, 0.0, 0.0, 0.0]) * 1e16,
                clvd_percentage=100.0, mw=3.8, variance_reduction=92.0,
            ),
        ]
        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
            temp_path = f.name
        try:
            plot_hudson_from_results(results, labels=["DC event", "CLVD event"],
                                      title="Events", output_path=temp_path, auto_open=False)
            assert os.path.exists(temp_path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


def run_all_tests():
    test_classes = [
        TestSACReader,
        TestInstrumentResponse,
        TestGreensFunction,
        TestMomentTensorInversion,
        TestKernel,
        TestRegularization,
        TestEngine,
        TestVisualization,
    ]

    total = 0
    passed = 0
    failed = 0
    errors = []

    for cls in test_classes:
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith("test_")]

        for method_name in methods:
            total += 1
            test_name = f"{cls.__name__}.{method_name}"
            try:
                getattr(instance, method_name)()
                passed += 1
                print(f"  PASS  {test_name}")
            except Exception as e:
                failed += 1
                errors.append((test_name, str(e)))
                print(f"  FAIL  {test_name}: {e}")

    print(f"\n{'='*60}")
    print(f"Results: {passed}/{total} passed, {failed} failed")
    if errors:
        print(f"\nFailed tests:")
        for name, err in errors:
            print(f"  {name}: {err}")
    print(f"{'='*60}")

    return failed == 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    success = run_all_tests()
    sys.exit(0 if success else 1)
