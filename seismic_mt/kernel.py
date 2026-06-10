import numpy as np

try:
    from numba import jit, prange

    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False

    def jit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator

    prange = range


if _NUMBA_AVAILABLE:
    @jit(nopython=True, cache=True)
    def _jit_correlate_kernel(a, b, out):
        na = len(a)
        nb = len(b)
        nout = len(out)
        for i in prange(nout):
            s = 0.0
            for j in range(na):
                k = j - i + nb - 1
                if 0 <= k < nb:
                    s += a[j] * b[k]
            out[i] = s

    @jit(nopython=True, cache=True)
    def _jit_convolve_kernel(a, b, out):
        na = len(a)
        nb = len(b)
        nout = len(out)
        for i in prange(nout):
            s = 0.0
            j_start = max(0, i - nb + 1)
            j_end = min(na, i + 1)
            for j in range(j_start, j_end):
                k = i - j
                if 0 <= k < nb:
                    s += a[j] * b[k]
            out[i] = s

    @jit(nopython=True, cache=True)
    def _jit_build_greens_matrix_kernel(
        gf_data, obs_data, n_obs, n_mt, n_station_comp, out
    ):
        n_rows = n_station_comp * n_obs
        for sc in prange(n_station_comp):
            obs_base = sc * n_obs
            for m in range(n_mt):
                gf_base = (sc * n_mt + m) * n_obs
                for t in range(n_obs):
                    out[(sc * n_obs + t) * n_mt + m] = gf_data[gf_base + t]

    @jit(nopython=True, cache=True)
    def _jit_synthetics_kernel(mt, gf_data, n_obs, n_mt, n_station_comp, out):
        for sc in prange(n_station_comp):
            for t in range(n_obs):
                s = 0.0
                for m in range(n_mt):
                    gf_base = (sc * n_mt + m) * n_obs
                    s += mt[m] * gf_data[gf_base + t]
                out[sc * n_obs + t] = s

    @jit(nopython=True, cache=True)
    def _jit_taper_kernel(data, n, n_taper, out):
        for i in prange(n):
            if i < n_taper:
                out[i] = data[i] * 0.5 * (1.0 - np.cos(np.pi * i / n_taper))
            elif i >= n - n_taper:
                out[i] = data[i] * 0.5 * (1.0 - np.cos(np.pi * (n - i) / n_taper))
            else:
                out[i] = data[i]

    @jit(nopython=True, cache=True)
    def _jit_normalize_kernel(data, n):
        mean = 0.0
        for i in range(n):
            mean += data[i]
        mean /= n
        std = 0.0
        for i in range(n):
            std += (data[i] - mean) ** 2
        std = np.sqrt(std / n)
        if std > 1e-30:
            for i in range(n):
                data[i] = (data[i] - mean) / std
        return std

    @jit(nopython=True, cache=True)
    def _jit_variance_reduction_kernel(obs, syn, n):
        num = 0.0
        den = 0.0
        for i in range(n):
            r = obs[i] - syn[i]
            num += r * r
            den += obs[i] * obs[i]
        return 1.0 - num / den if den > 0.0 else 0.0

    @jit(nopython=True, cache=True)
    def _jit_mt_norm_kernel(mt, n):
        s = 0.0
        for i in range(n):
            s += mt[i] * mt[i]
        return np.sqrt(0.5 * s)

else:
    def _jit_correlate_kernel(a, b, out):
        result = np.correlate(a, b, mode="full")
        out[:len(result)] = result

    def _jit_convolve_kernel(a, b, out):
        result = np.convolve(a, b, mode="full")
        out[:len(result)] = result

    def _jit_build_greens_matrix_kernel(gf_data, obs_data, n_obs, n_mt, n_station_comp, out):
        for sc in range(n_station_comp):
            for m in range(n_mt):
                gf_base = (sc * n_mt + m) * n_obs
                for t in range(n_obs):
                    out[(sc * n_obs + t) * n_mt + m] = gf_data[gf_base + t]

    def _jit_synthetics_kernel(mt, gf_data, n_obs, n_mt, n_station_comp, out):
        for sc in range(n_station_comp):
            for t in range(n_obs):
                s = 0.0
                for m in range(n_mt):
                    gf_base = (sc * n_mt + m) * n_obs
                    s += mt[m] * gf_data[gf_base + t]
                out[sc * n_obs + t] = s

    def _jit_taper_kernel(data, n, n_taper, out):
        for i in range(n):
            if i < n_taper:
                out[i] = data[i] * 0.5 * (1.0 - np.cos(np.pi * i / n_taper))
            elif i >= n - n_taper:
                out[i] = data[i] * 0.5 * (1.0 - np.cos(np.pi * (n - i) / n_taper))
            else:
                out[i] = data[i]

    def _jit_normalize_kernel(data, n):
        mean = np.mean(data[:n])
        std = np.std(data[:n])
        if std > 1e-30:
            data[:n] = (data[:n] - mean) / std
        return std

    def _jit_variance_reduction_kernel(obs, syn, n):
        num = np.sum((obs[:n] - syn[:n]) ** 2)
        den = np.sum(obs[:n] ** 2)
        return 1.0 - num / den if den > 0.0 else 0.0

    def _jit_mt_norm_kernel(mt, n):
        return np.sqrt(0.5 * np.sum(mt[:n] ** 2))


def jit_correlate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    out = np.zeros(na + nb - 1, dtype=np.float64)
    _jit_correlate_kernel(a, b, out)
    return out


def jit_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    out = np.zeros(na + nb - 1, dtype=np.float64)
    _jit_convolve_kernel(a, b, out)
    return out


def jit_build_greens_matrix(
    gf_data: np.ndarray,
    obs_data: np.ndarray,
    n_obs: int,
    n_mt: int = 6,
    n_station_comp: int = 1,
) -> np.ndarray:
    gf_data = np.ascontiguousarray(gf_data, dtype=np.float64)
    obs_data = np.ascontiguousarray(obs_data, dtype=np.float64)
    n_rows = n_station_comp * n_obs
    out = np.zeros(n_rows * n_mt, dtype=np.float64)
    _jit_build_greens_matrix_kernel(gf_data, obs_data, n_obs, n_mt, n_station_comp, out)
    return out.reshape(n_rows, n_mt)


def jit_synthetics(
    mt: np.ndarray,
    gf_data: np.ndarray,
    n_obs: int,
    n_mt: int = 6,
    n_station_comp: int = 1,
) -> np.ndarray:
    mt = np.ascontiguousarray(mt, dtype=np.float64)
    gf_data = np.ascontiguousarray(gf_data, dtype=np.float64)
    n_total = n_station_comp * n_obs
    out = np.zeros(n_total, dtype=np.float64)
    _jit_synthetics_kernel(mt, gf_data, n_obs, n_mt, n_station_comp, out)
    return out


def jit_taper(data: np.ndarray, fraction: float = 0.05) -> np.ndarray:
    data = np.ascontiguousarray(data, dtype=np.float64)
    n = len(data)
    n_taper = int(n * fraction)
    out = np.zeros(n, dtype=np.float64)
    _jit_taper_kernel(data, n, n_taper, out)
    return out


def jit_normalize(data: np.ndarray) -> np.ndarray:
    data = np.ascontiguousarray(data, dtype=np.float64).copy()
    _jit_normalize_kernel(data, len(data))
    return data


def jit_variance_reduction(obs: np.ndarray, syn: np.ndarray) -> float:
    obs = np.ascontiguousarray(obs, dtype=np.float64)
    syn = np.ascontiguousarray(syn, dtype=np.float64)
    n = min(len(obs), len(syn))
    return float(_jit_variance_reduction_kernel(obs, syn, n))
