"""Read one manifest row as mono float32 audio at 24 kHz.

For large training runs, iterate VieNeu rows grouped by Arrow shard instead of
calling this random-access helper for every sample: Arrow stream lookup is linear.
"""

from __future__ import annotations

import io
import math
from collections import defaultdict

from runtime_resources import cpu_thread_count

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def _read_arrow_bytes(shard: str, row_number: int) -> bytes:
    import pyarrow as pa
    import pyarrow.ipc as ipc

    remaining = int(row_number)
    if remaining < 0:
        raise IndexError(row_number)
    with pa.memory_map(shard, "r") as mapped:
        reader = ipc.open_stream(mapped)
        for batch in reader:
            if remaining < batch.num_rows:
                audio = batch.column(batch.schema.get_field_index("audio"))[remaining].as_py()
                data = audio.get("bytes") if audio else None
                if not data:
                    raise ValueError(f"Missing embedded audio: {shard} row {row_number}")
                return data
            remaining -= batch.num_rows
    raise IndexError(f"Arrow row {row_number} beyond end of {shard}")


def load_audio_24k(row: dict[str, str]) -> tuple[np.ndarray, int]:
    """Return (mono float32 PCM, 24000); keep natural energy, no loudness equalization."""
    kind = row["storage_kind"]
    if kind == "wav":
        source = row["audio_path"]
    elif kind == "arrow":
        source = io.BytesIO(_read_arrow_bytes(row["arrow_shard"], int(row["arrow_row"])))
    else:
        raise ValueError(f"Unknown storage_kind: {kind}")
    return _decode_24k(row, source)


def _decode_24k(row: dict[str, str], source) -> tuple[np.ndarray, int]:
    audio, source_rate = sf.read(source, dtype="float32", always_2d=True)
    if int(source_rate) != int(row["sample_rate_hz"]):
        raise ValueError(f"Sample-rate mismatch for {row['sample_id']}: {source_rate}")
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Empty or nonfinite audio: {row['sample_id']}")
    mono = audio.mean(axis=1, dtype=np.float32)
    target_rate = int(row["target_sample_rate_hz"])
    if target_rate != source_rate:
        divisor = math.gcd(int(source_rate), target_rate)
        mono = resample_poly(mono, target_rate // divisor, int(source_rate) // divisor).astype(np.float32)
    if mono.size == 0 or not np.isfinite(mono).all():
        raise ValueError(f"Invalid resampled audio: {row['sample_id']}")
    # Polyphase resampling can overshoot slightly even when the source PCM is valid.
    np.clip(mono, -1.0, 1.0, out=mono)
    return mono, target_rate


def iter_arrow_audio_24k(rows):
    """Yield (row, mono, rate) while reading each Arrow shard once in row order.

    ``rows`` must have manifest fields, including arrow_shard/arrow_row and
    sample_rate_hz/target_sample_rate_hz. This avoids an O(N²) random scan.
    """
    import pyarrow as pa
    import pyarrow.ipc as ipc

    pa.set_cpu_count(cpu_thread_count())
    grouped = defaultdict(dict)
    for row in rows:
        if row["storage_kind"] != "arrow":
            raise ValueError(f"Expected arrow row: {row['sample_id']}")
        index = int(row["arrow_row"])
        if index in grouped[row["arrow_shard"]]:
            raise ValueError(f"Duplicate Arrow index {index} in {row['arrow_shard']}")
        grouped[row["arrow_shard"]][index] = row
    for shard in sorted(grouped):
        requested = grouped[shard]
        seen = 0
        offset = 0
        with pa.memory_map(shard, "r") as mapped:
            reader = ipc.open_stream(mapped)
            for batch in reader:
                column = batch.column(batch.schema.get_field_index("audio"))
                for i in range(batch.num_rows):
                    row = requested.get(offset + i)
                    if row is None:
                        continue
                    audio = column[i].as_py()
                    payload = audio.get("bytes") if audio else None
                    if not payload:
                        raise ValueError(f"Missing Arrow audio: {row['sample_id']}")
                    yield row, *_decode_24k(row, io.BytesIO(payload))
                    seen += 1
                offset += batch.num_rows
        if seen != len(requested):
            raise IndexError(f"Found {seen}/{len(requested)} requested rows in {shard}")
