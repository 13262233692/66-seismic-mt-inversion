from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple, Union

import numpy as np


@dataclass
class PAZ:
    poles: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.complex128))
    zeros: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.complex128))
    gain: float = 1.0
    sensitivity: float = 1.0

    def evaluate(self, freqs: np.ndarray) -> np.ndarray:
        resp = np.full(len(freqs), self.gain * self.sensitivity, dtype=np.complex128)
        for z in self.zeros:
            resp *= (2j * np.pi * freqs - z)
        for p in self.poles:
            resp /= (2j * np.pi * freqs - p)
        return resp


@dataclass
class FreqResponseTable:
    freqs: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    amplitude: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    phase: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    def evaluate(self, freqs: np.ndarray) -> np.ndarray:
        amp = np.interp(
            np.abs(freqs), self.freqs, self.amplitude, left=0.0, right=0.0
        )
        phi = np.interp(
            np.abs(freqs), self.freqs, self.phase, left=0.0, right=0.0
        )
        return amp * np.exp(1j * phi)


InstrumentResponse = Union[PAZ, FreqResponseTable]

_SAC_PAZ = {
    "BK-1": PAZ(
        poles=np.array([
            -0.037004 + 0.037016j, -0.037004 - 0.037016j,
            -251.33 + 0.0j, -131.04 - 467.29j,
            -131.04 + 467.29j,
        ], dtype=np.complex128),
        zeros=np.array([0.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128),
        gain=1.0,
        sensitivity=3.219e3,
    ),
    "BK-2": PAZ(
        poles=np.array([
            -0.037004 + 0.037016j, -0.037004 - 0.037016j,
            -251.33 + 0.0j, -131.04 - 467.29j,
            -131.04 + 467.29j,
        ], dtype=np.complex128),
        zeros=np.array([0.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128),
        gain=1.0,
        sensitivity=3.219e3,
    ),
}


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _cosine_taper(n: int, fraction: float = 0.05) -> np.ndarray:
    if fraction <= 0 or fraction >= 0.5:
        return np.ones(n)
    n_taper = int(n * fraction)
    taper = np.ones(n)
    taper[:n_taper] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_taper) / n_taper))
    taper[-n_taper:] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_taper, 0, -1) / n_taper))
    return taper


def remove_instrument_response(
    data: np.ndarray,
    delta: float,
    response: InstrumentResponse,
    water_level: float = 0.01,
    freq_min: Optional[float] = None,
    freq_max: Optional[float] = None,
    taper_fraction: float = 0.05,
    pad_to_pow2: bool = True,
    output: str = "DISP",
) -> np.ndarray:
    n = len(data)
    dt = float(delta)

    taper = _cosine_taper(n, taper_fraction)
    tapered = data.astype(np.float64) * taper

    if pad_to_pow2:
        nfft = _next_pow2(n)
    else:
        nfft = n

    freqs = np.fft.rfftfreq(nfft, d=dt)

    data_fft = np.fft.rfft(tapered, n=nfft)

    if isinstance(response, PAZ):
        resp = response.evaluate(freqs)
    elif isinstance(response, FreqResponseTable):
        resp = response.evaluate(freqs)
    else:
        raise TypeError(f"Unsupported response type: {type(response)}")

    resp_abs = np.abs(resp)
    max_abs = np.max(resp_abs)
    if max_abs == 0:
        raise ValueError("Instrument response has zero amplitude everywhere")

    threshold = max_abs * water_level
    stable_resp = np.where(resp_abs > threshold, resp, threshold * resp / (resp_abs + 1e-30))

    decon = data_fft / stable_resp

    nyquist = 1.0 / (2.0 * dt)
    if freq_min is not None and freq_min > 0:
        freq_taper_lo = np.minimum(freqs / freq_min, 1.0)
        decon *= freq_taper_lo

    if freq_max is not None and freq_max < nyquist:
        freq_taper_hi = np.minimum((nyquist - freqs) / (nyquist - freq_max), 1.0)
        freq_taper_hi = np.clip(freq_taper_hi, 0.0, 1.0)
        decon *= freq_taper_hi

    output_upper = output.upper()
    if output_upper == "DISP":
        pass
    elif output_upper == "VEL":
        with np.errstate(divide="ignore", invalid="ignore"):
            decon *= 2j * np.pi * freqs
        decon[0] = 0.0
    elif output_upper == "ACC":
        with np.errstate(divide="ignore", invalid="ignore"):
            decon *= -(2j * np.pi * freqs) ** 2
        decon[0] = 0.0
    else:
        raise ValueError(f"Unknown output type: {output}. Use 'DISP', 'VEL', or 'ACC'.")

    decon[0] = 0.0

    result = np.fft.irfft(decon, n=nfft)[:n]

    result *= taper

    return result


def apply_bandpass(
    data: np.ndarray,
    delta: float,
    freq_min: float,
    freq_max: float,
    corners: int = 4,
    zerophase: bool = True,
) -> np.ndarray:
    from scipy.signal import sosfilt, sosfiltfilt, butter

    nyquist = 1.0 / (2.0 * delta)
    if freq_max >= nyquist:
        freq_max = nyquist * 0.999

    sos = butter(corners, [freq_min, freq_max], btype="band", output="sos", fs=1.0 / delta)

    if zerophase:
        return sosfiltfilt(sos, data)
    else:
        return sosfilt(sos, data)


def apply_highpass(
    data: np.ndarray,
    delta: float,
    freq_min: float,
    corners: int = 4,
    zerophase: bool = True,
) -> np.ndarray:
    from scipy.signal import sosfilt, sosfiltfilt, butter

    sos = butter(corners, freq_min, btype="high", output="sos", fs=1.0 / delta)

    if zerophase:
        return sosfiltfilt(sos, data)
    else:
        return sosfilt(sos, data)


def apply_lowpass(
    data: np.ndarray,
    delta: float,
    freq_max: float,
    corners: int = 4,
    zerophase: bool = True,
) -> np.ndarray:
    from scipy.signal import sosfilt, sosfiltfilt, butter

    nyquist = 1.0 / (2.0 * delta)
    if freq_max >= nyquist:
        freq_max = nyquist * 0.999

    sos = butter(corners, freq_max, btype="low", output="sos", fs=1.0 / delta)

    if zerophase:
        return sosfiltfilt(sos, data)
    else:
        return sosfilt(sos, data)


def rotate_ne_to_rt(
    north: np.ndarray,
    east: np.ndarray,
    baz: float,
) -> Tuple[np.ndarray, np.ndarray]:
    baz_rad = np.radians(baz)
    rad = baz_rad - np.pi / 2.0

    r = -east * np.sin(rad) - north * np.cos(rad)
    t = -east * np.cos(rad) + north * np.sin(rad)

    return r, t
