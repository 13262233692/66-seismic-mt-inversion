import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Optional, Union

import numpy as np

_FLOAT_HDR_FIELDS = [
    ("delta", 0), ("depmin", 1), ("depmax", 2), ("scale", 3),
    ("odelta", 4), ("b", 5), ("e", 6), ("o", 7), ("a", 8),
    ("t0", 10), ("t1", 11), ("t2", 12), ("t3", 13),
    ("t4", 14), ("t5", 15), ("t6", 16), ("t7", 17),
    ("t8", 18), ("t9", 19), ("f", 20),
    ("stla", 31), ("stlo", 32), ("stel", 33), ("stdp", 34),
    ("evla", 35), ("evlo", 36), ("evel", 37), ("evdp", 38),
    ("dist", 40), ("az", 41), ("baz", 42), ("gcarc", 43),
    ("depmen", 46), ("cmpaz", 47), ("cmpinc", 48),
    ("user0", 60), ("user1", 61), ("user2", 62), ("user3", 63),
    ("user4", 64), ("user5", 65), ("user6", 66), ("user7", 67),
    ("user8", 68), ("user9", 69),
]

_INT_HDR_FIELDS = [
    ("nzyear", 70), ("nzjday", 71), ("nzhour", 72), ("nzmin", 73),
    ("nzsec", 74), ("nzmsec", 75), ("nvhdr", 76),
    ("norid", 77), ("nevid", 78), ("npts", 79),
    ("nwfid", 81), ("nxsize", 82), ("nysize", 83),
    ("iftype", 85), ("idep", 86), ("iztype", 87),
    ("iinst", 89), ("istreg", 90), ("ievreg", 91),
    ("ievttyp", 92), ("iqual", 93), ("isynth", 94),
]

_LOGICAL_HDR_FIELDS = [
    ("leven", 100), ("lpspol", 101), ("lovrok", 102), ("lcalda", 103),
]

_CHAR_HDR_LAYOUT = [
    ("kevnm", 0, 16),
    ("kstnm", 1, 8),
    ("khole", 2, 8),
    ("kcmpnm", 3, 8),
    ("knetwk", 4, 8),
    ("kdatrd", 5, 8),
    ("kinst", 6, 8),
    ("kuser0", 7, 8),
    ("kuser1", 8, 8),
    ("kuser2", 9, 8),
]

_SAC_IFTYPE = {1: "itime", 2: "irlim", 3: "iamph", 4: "ixy", 5: "iunkn"}
_SAC_UNDEF_FLOAT = -12345.0
_SAC_UNDEF_INT = -12345
_SAC_UNDEF_CHAR = "-12345  "

_FLOAT_HEADER_SIZE = 70 * 4
_INT_HEADER_SIZE = 40 * 4
_CHAR_HEADER_SIZE = 24 * 8
_TOTAL_HEADER_SIZE = _FLOAT_HEADER_SIZE + _INT_HEADER_SIZE + _CHAR_HEADER_SIZE


@dataclass
class SACHeader:
    delta: float = _SAC_UNDEF_FLOAT
    depmin: float = _SAC_UNDEF_FLOAT
    depmax: float = _SAC_UNDEF_FLOAT
    scale: float = _SAC_UNDEF_FLOAT
    odelta: float = _SAC_UNDEF_FLOAT
    b: float = 0.0
    e: float = _SAC_UNDEF_FLOAT
    o: float = _SAC_UNDEF_FLOAT
    a: float = _SAC_UNDEF_FLOAT
    t0: float = _SAC_UNDEF_FLOAT
    t1: float = _SAC_UNDEF_FLOAT
    t2: float = _SAC_UNDEF_FLOAT
    t3: float = _SAC_UNDEF_FLOAT
    t4: float = _SAC_UNDEF_FLOAT
    t5: float = _SAC_UNDEF_FLOAT
    t6: float = _SAC_UNDEF_FLOAT
    t7: float = _SAC_UNDEF_FLOAT
    t8: float = _SAC_UNDEF_FLOAT
    t9: float = _SAC_UNDEF_FLOAT
    f: float = _SAC_UNDEF_FLOAT
    stla: float = _SAC_UNDEF_FLOAT
    stlo: float = _SAC_UNDEF_FLOAT
    stel: float = _SAC_UNDEF_FLOAT
    stdp: float = _SAC_UNDEF_FLOAT
    evla: float = _SAC_UNDEF_FLOAT
    evlo: float = _SAC_UNDEF_FLOAT
    evel: float = _SAC_UNDEF_FLOAT
    evdp: float = _SAC_UNDEF_FLOAT
    dist: float = _SAC_UNDEF_FLOAT
    az: float = _SAC_UNDEF_FLOAT
    baz: float = _SAC_UNDEF_FLOAT
    gcarc: float = _SAC_UNDEF_FLOAT
    depmen: float = _SAC_UNDEF_FLOAT
    cmpaz: float = _SAC_UNDEF_FLOAT
    cmpinc: float = _SAC_UNDEF_FLOAT
    user0: float = _SAC_UNDEF_FLOAT
    user1: float = _SAC_UNDEF_FLOAT
    user2: float = _SAC_UNDEF_FLOAT
    user3: float = _SAC_UNDEF_FLOAT
    user4: float = _SAC_UNDEF_FLOAT
    user5: float = _SAC_UNDEF_FLOAT
    user6: float = _SAC_UNDEF_FLOAT
    user7: float = _SAC_UNDEF_FLOAT
    user8: float = _SAC_UNDEF_FLOAT
    user9: float = _SAC_UNDEF_FLOAT

    nzyear: int = _SAC_UNDEF_INT
    nzjday: int = _SAC_UNDEF_INT
    nzhour: int = _SAC_UNDEF_INT
    nzmin: int = _SAC_UNDEF_INT
    nzsec: int = _SAC_UNDEF_INT
    nzmsec: int = _SAC_UNDEF_INT
    nvhdr: int = 6
    norid: int = _SAC_UNDEF_INT
    nevid: int = _SAC_UNDEF_INT
    npts: int = 0
    nwfid: int = _SAC_UNDEF_INT
    nxsize: int = _SAC_UNDEF_INT
    nysize: int = _SAC_UNDEF_INT
    iftype: int = 1
    idep: int = _SAC_UNDEF_INT
    iztype: int = _SAC_UNDEF_INT
    iinst: int = _SAC_UNDEF_INT
    istreg: int = _SAC_UNDEF_INT
    ievreg: int = _SAC_UNDEF_INT
    ievtttyp: int = _SAC_UNDEF_INT
    iqual: int = _SAC_UNDEF_INT
    isynth: int = _SAC_UNDEF_INT

    leven: int = 1
    lpspol: int = 1
    lovrok: int = 1
    lcalda: int = 1

    kevnm: str = _SAC_UNDEF_CHAR
    kstnm: str = _SAC_UNDEF_CHAR
    khole: str = _SAC_UNDEF_CHAR
    kcmpnm: str = _SAC_UNDEF_CHAR
    knetwk: str = _SAC_UNDEF_CHAR
    kdatrd: str = _SAC_UNDEF_CHAR
    kinst: str = _SAC_UNDEF_CHAR
    kuser0: str = _SAC_UNDEF_CHAR
    kuser1: str = _SAC_UNDEF_CHAR
    kuser2: str = _SAC_UNDEF_CHAR


@dataclass
class SACFile:
    header: SACHeader = field(default_factory=SACHeader)
    data: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))

    @property
    def delta(self) -> float:
        return self.header.delta

    @property
    def npts(self) -> int:
        return self.header.npts

    @property
    def sampling_rate(self) -> float:
        return 1.0 / self.header.delta if self.header.delta > 0 else 0.0

    @property
    def times(self) -> np.ndarray:
        return self.header.b + np.arange(self.header.npts) * self.header.delta

    @property
    def station(self) -> str:
        return self.header.kstnm.strip()

    @property
    def network(self) -> str:
        return self.header.knetwk.strip()

    @property
    def component(self) -> str:
        return self.header.kcmpnm.strip()

    @property
    def event_name(self) -> str:
        return self.header.kevnm.strip()


def _detect_byte_order(float_buf: np.ndarray, int_buf: np.ndarray) -> str:
    nvhdr_le = int_buf[6]
    nvhdr_be = int_buf[6]
    if 1 <= nvhdr_le <= 10:
        return "<"
    swapped = int_buf.byteswap()
    if 1 <= swapped[6] <= 10:
        return ">"
    if 0 <= float_buf[0] <= 100 and float_buf[0] > 0:
        return "<"
    return ">"


def read_sac(filepath: Union[str, Path]) -> SACFile:
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"SAC file not found: {filepath}")

    with open(filepath, "rb") as f:
        raw = f.read()

    if len(raw) < _TOTAL_HEADER_SIZE:
        raise ValueError(
            f"File too short ({len(raw)} bytes) to contain SAC header "
            f"({_TOTAL_HEADER_SIZE} bytes required)"
        )

    float_buf = np.frombuffer(raw[:_FLOAT_HEADER_SIZE], dtype=np.float32).copy()
    int_buf = np.frombuffer(
        raw[_FLOAT_HEADER_SIZE:_FLOAT_HEADER_SIZE + _INT_HEADER_SIZE],
        dtype=np.int32,
    ).copy()

    byte_order = _detect_byte_order(float_buf, int_buf)

    if byte_order == ">":
        float_buf = float_buf.byteswap()
        int_buf = int_buf.byteswap()

    char_offset = _FLOAT_HEADER_SIZE + _INT_HEADER_SIZE
    char_raw = raw[char_offset:char_offset + _CHAR_HEADER_SIZE]

    header = SACHeader()

    for name, idx in _FLOAT_HDR_FIELDS:
        val = float(float_buf[idx])
        if not (val == _SAC_UNDEF_FLOAT and name != "b"):
            setattr(header, name, val)

    for name, idx in _INT_HDR_FIELDS:
        val = int(int_buf[idx - 70])
        if val != _SAC_UNDEF_INT or name in ("nvhdr", "npts"):
            setattr(header, name, val)

    for name, idx, length in _CHAR_HDR_LAYOUT:
        start = idx * 8
        end = start + length
        raw_str = char_raw[start:end]
        try:
            val = raw_str.decode("ascii").rstrip("\x00").rstrip()
        except UnicodeDecodeError:
            val = raw_str.decode("latin-1").rstrip("\x00").rstrip()
        setattr(header, name, val)

    for name, idx in _LOGICAL_HDR_FIELDS:
        val = int(int_buf[idx - 70])
        setattr(header, name, val)

    if header.nvhdr >= 6:
        data_offset = _TOTAL_HEADER_SIZE
    else:
        data_offset = 632

    remaining = len(raw) - data_offset
    if header.npts <= 0:
        header.npts = remaining // 4

    iftype = header.iftype
    if iftype in (2, 3):
        n_data = header.npts * 2
    else:
        n_data = header.npts

    data_bytes = raw[data_offset:data_offset + n_data * 4]
    if len(data_bytes) < n_data * 4:
        n_data = len(data_bytes) // 4

    data = np.frombuffer(data_bytes[:n_data * 4], dtype=np.float32).copy()
    if byte_order == ">":
        data = data.byteswap()

    if iftype in (2, 3) and len(data) >= header.npts * 2:
        data = data[:header.npts * 2].reshape(2, header.npts)

    return SACFile(header=header, data=data)


def write_sac(sac: SACFile, filepath: Union[str, Path]) -> None:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    float_buf = np.full(70, _SAC_UNDEF_FLOAT, dtype=np.float32)
    int_buf = np.full(40, _SAC_UNDEF_INT, dtype=np.int32)
    char_buf = bytearray(_CHAR_HEADER_SIZE)

    for name, idx in _FLOAT_HDR_FIELDS:
        val = getattr(sac.header, name, _SAC_UNDEF_FLOAT)
        if val != _SAC_UNDEF_FLOAT or name in ("b", "delta"):
            float_buf[idx] = val

    for name, idx in _INT_HDR_FIELDS:
        val = getattr(sac.header, name, _SAC_UNDEF_INT)
        if val != _SAC_UNDEF_INT or name in ("nvhdr", "npts", "iftype"):
            int_buf[idx - 70] = val

    for name, idx in _LOGICAL_HDR_FIELDS:
        val = getattr(sac.header, name, 1)
        int_buf[idx - 70] = 1 if val else 0

    for name, cidx, length in _CHAR_HDR_LAYOUT:
        val = getattr(sac.header, name, _SAC_UNDEF_CHAR)
        encoded = val.ljust(length).encode("ascii")[:length]
        start = cidx * 8
        char_buf[start:start + length] = encoded

    data = sac.data
    if data.ndim == 2:
        data = data.flatten()

    with open(filepath, "wb") as f:
        f.write(float_buf.tobytes())
        f.write(int_buf.tobytes())
        f.write(bytes(char_buf))
        f.write(data.astype(np.float32).tobytes())


def read_sac_stream(buffer: bytes) -> SACFile:
    import io
    tmp = io.BytesIO(buffer)
    tmp_path = Path("__sac_stream_tmp__")

    float_buf = np.frombuffer(buffer[:_FLOAT_HEADER_SIZE], dtype=np.float32).copy()
    int_buf = np.frombuffer(
        buffer[_FLOAT_HEADER_SIZE:_FLOAT_HEADER_SIZE + _INT_HEADER_SIZE],
        dtype=np.int32,
    ).copy()

    byte_order = _detect_byte_order(float_buf, int_buf)
    if byte_order == ">":
        float_buf = float_buf.byteswap()
        int_buf = int_buf.byteswap()

    header = SACHeader()

    for name, idx in _FLOAT_HDR_FIELDS:
        val = float(float_buf[idx])
        if not (val == _SAC_UNDEF_FLOAT and name != "b"):
            setattr(header, name, val)

    for name, idx in _INT_HDR_FIELDS:
        val = int(int_buf[idx - 70])
        if val != _SAC_UNDEF_INT or name in ("nvhdr", "npts"):
            setattr(header, name, val)

    char_offset = _FLOAT_HEADER_SIZE + _INT_HEADER_SIZE
    char_raw = buffer[char_offset:char_offset + _CHAR_HEADER_SIZE]

    for name, cidx, length in _CHAR_HDR_LAYOUT:
        start = cidx * 8
        end = start + length
        raw_str = char_raw[start:end]
        try:
            val = raw_str.decode("ascii").rstrip("\x00").rstrip()
        except UnicodeDecodeError:
            val = raw_str.decode("latin-1").rstrip("\x00").rstrip()
        setattr(header, name, val)

    for name, idx in _LOGICAL_HDR_FIELDS:
        val = int(int_buf[idx - 70])
        setattr(header, name, val)

    if header.nvhdr >= 6:
        data_offset = _TOTAL_HEADER_SIZE
    else:
        data_offset = 632

    remaining = len(buffer) - data_offset
    n_data = min(header.npts, remaining // 4) if header.npts > 0 else remaining // 4
    header.npts = n_data

    data = np.frombuffer(
        buffer[data_offset:data_offset + n_data * 4], dtype=np.float32
    ).copy()
    if byte_order == ">":
        data = data.byteswap()

    return SACFile(header=header, data=data)
