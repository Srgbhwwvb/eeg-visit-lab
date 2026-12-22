"""Small strict reader for the continuous 6 x 125 Hz NeuroPlay export."""

import hashlib
from dataclasses import dataclass
from datetime import datetime

import numpy as np

CHANNELS = ("O1", "T3", "Fp1", "Fp2", "T4", "O2")
FS = 125
MAX_BYTES = 8 * 1024**2


@dataclass
class Recording:
    samples: np.ndarray  # channel x second x sample, microvolts
    clipped: np.ndarray
    date: str
    digest: str
    events: int
    unknown_length: bool
    scale: float


def read_edf(data: bytes) -> Recording:
    if len(data) < 256 or data[:8].strip() != b"0":
        raise ValueError(
            "Нет заголовка EDF. Нужен исходный сигнал, без преобразования в Excel."
        )
    if len(data) > MAX_BYTES:
        raise ValueError("Размер записи превышает 8 МБ.")
    n = int(data[252:256])
    h = int(data[184:192])
    if (
        n not in (7, 8)
        or h != 256 * (1 + n)
        or h > len(data)
        or data[192:197] != b"EDF+C"
        or float(data[244:252]) != 1
    ):
        raise ValueError("Нужен непрерывный EDF+C с блоками по 1 с и шестью каналами.")
    fields = []
    off = 256
    for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
        fields.append(
            [
                data[off + i * width : off + (i + 1) * width].strip().decode("latin1")
                for i in range(n)
            ]
        )
        off += n * width
    labels = fields[0]
    if set(labels[:6]) != set(CHANNELS) or any(
        t != "EDF Annotations" for t in labels[6:]
    ):
        raise ValueError("Нужны O1, T3, Fp1, Fp2, T4 и O2, затем каналы аннотаций.")
    sizes = list(map(int, fields[8]))
    if (
        sizes[:6] != [FS] * 6
        or min(sizes) <= 0
        or any(s not in ("uV", "µV") for s in fields[2][:6])
    ):
        raise ValueError("Ожидаются 125 Гц и мкВ.")
    step = sum(sizes)
    count, residue = divmod(len(data) - h, 2 * step)
    declared = int(data[236:244])
    if residue or declared not in (count, -1) or count == 0:
        raise ValueError("Пустая или неполная запись EDF.")
    x = np.frombuffer(data, dtype="<i2", offset=h).reshape(count, step)
    order = [labels.index(c) for c in CHANNELS]
    raw = x[:, : 6 * FS].reshape(count, 6, FS).transpose(1, 0, 2)[order]
    lo, hi, dlo, dhi = [np.array(f[:6], float)[order, None, None] for f in fields[3:7]]
    if (
        not np.isfinite([lo, hi, dlo, dhi]).all()
        or (hi <= lo).any()
        or (dhi <= dlo).any()
        or np.max(np.abs([lo, hi])) > 1e6
    ):
        raise ValueError("Неверная калибровка каналов.")
    uv = (raw - dlo) * ((hi - lo) / (dhi - dlo)) + lo
    if not np.isfinite(uv).all():
        raise ValueError("Ошибка пересчёта амплитуд.")
    ann = x[:, 6 * FS :].tobytes()
    events = sum(
        bool(msg) for tal in ann.split(b"\x00") if tal for msg in tal.split(b"\x14")[1:]
    )
    date = (
        datetime.strptime(data[168:176].decode("ascii"), "%d.%m.%y").date().isoformat()
    )
    return Recording(
        uv,
        (raw <= dlo) | (raw >= dhi),
        date,
        hashlib.sha256(raw.tobytes()).hexdigest(),
        events,
        declared == -1,
        float(hi[0, 0, 0]),
    )


def synthetic(seed=12, seconds=48, damage=True):
    """Fictitious EDF+C bytes with optional contact loss. No source recordings."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * FS) / FS
    uv = rng.normal(0, 7, (6, len(t))) + np.linspace(11, 4, 6)[:, None] * np.sin(
        2 * np.pi * 10 * t
    )
    uv += 4 * np.sin(2 * np.pi * 6 * t) * (1 + 0.6 * np.cos(2 * np.pi * 2 * t))
    if damage:
        uv[2, 3 * FS : 12 * FS] = 0
        uv[4, 14 * FS : 17 * FS] = 1200 * np.sin(2 * np.pi * 27 * t[14 * FS : 17 * FS])

    def pad(s, w):
        return str(s).ljust(w).encode("ascii")

    header = b"".join(
        pad(s, w)
        for s, w in zip(
            (
                0,
                "X X X X",
                "Startdate 01-JAN-2026 X X Demo",
                "01.01.26",
                "10.00.00",
                2048,
                "EDF+C",
                seconds,
                1,
                7,
            ),
            (8, 80, 80, 8, 8, 8, 44, 8, 8, 4),
        )
    )
    for values, width in [
        (list(CHANNELS) + ["EDF Annotations"], 16),
        ([""] * 7, 80),
        (["uV"] * 6 + [""], 8),
        ([-2000] * 6 + [-1], 8),
        ([2000] * 6 + [1], 8),
        ([-32768] * 7, 8),
        ([32767] * 7, 8),
        ([""] * 7, 80),
        ([FS] * 6 + [57], 8),
        ([""] * 7, 32),
    ]:
        header += b"".join(pad(s, width) for s in values)
    digital = (
        np.rint((uv + 2000) * 65535 / 4000 - 32768)
        .clip(-32768, 32767)
        .astype("<i2")
        .reshape(6, seconds, FS)
    )
    return header + b"".join(
        digital[:, i].tobytes() + f"+{i}\x14\x14".encode().ljust(114, b"\0")
        for i in range(seconds)
    )
