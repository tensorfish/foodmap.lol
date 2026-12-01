"""
Bit-for-bit identical 128-bucket signed character 3/4-gram FNV-1a hasher
(shared between Python training and browser JS live inference, inspired by vercel-labs/gpu-lexer).
"""

from __future__ import annotations
import math
import re
from typing import Iterable, List, Tuple
import numpy as np

_CLEAN_RE = re.compile(r"[^a-z\s'-]+")
_SPACE_RE = re.compile(r"\s+")


def fnv1a_32(s: str) -> int:
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


from functools import lru_cache


@lru_cache(maxsize=32768)
def _token_bucket_delta(raw: str) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    t = _SPACE_RE.sub(" ", _CLEAN_RE.sub(" ", raw.lower())).strip()
    if len(t) < 2:
        return (), ()
    padded = f"^{t}$"
    n = len(padded)
    acc: dict[int, float] = {}
    for g_len in (3, 4):
        if n < g_len:
            continue
        for i in range(n - g_len + 1):
            h = fnv1a_32(padded[i : i + g_len])
            b = h & 127
            acc[b] = acc.get(b, 0.0) + (1.0 if (h & 128) else -1.0)
    return tuple(acc.keys()), tuple(acc.values())


def char_ngram_hash_128(tokens: Iterable[str], scale: float = 0.55) -> np.ndarray:
    """Hash canonical/raw ingredient tokens into 128 signed L2-normalized buckets."""
    vec = np.zeros(128, dtype=np.float32)
    any_hit = False
    for raw in tokens:
        if not raw:
            continue
        bs, vs = _token_bucket_delta(str(raw))
        if bs:
            any_hit = True
            for b, v in zip(bs, vs):
                vec[b] += v
    if any_hit:
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec *= (scale / norm)
    return vec


def pack_int6_rows(W: np.ndarray) -> tuple[bytes, np.ndarray]:
    """
    Symmetric per-row int6 quantization ([-31..+31]) with gpu-lexer 4-to-3 bit packing.
    W shape: [out_dim, in_dim], where in_dim % 4 == 0 (or total elements % 4 == 0).
    Returns (packed_bytes, float32_scales[out_dim]).
    """
    W = np.asarray(W, dtype=np.float32)
    max_abs = np.max(np.abs(W), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 31.0, 1.0).astype(np.float32)
    q = np.clip(np.round(W / scales[:, None]), -31, 31).astype(np.int32)
    u = (q + 32).reshape(-1)  # 1..63 fits cleanly in 6 bits
    rem = u.size % 4
    if rem:
        u = np.concatenate([u, np.full(4 - rem, 32, dtype=np.int32)])
    u4 = u.reshape(-1, 4)
    b0 = (u4[:, 0] | ((u4[:, 1] & 0x03) << 6)).astype(np.uint8)
    b1 = ((u4[:, 1] >> 2) | ((u4[:, 2] & 0x0F) << 4)).astype(np.uint8)
    b2 = ((u4[:, 2] >> 4) | (u4[:, 3] << 2)).astype(np.uint8)
    packed = np.stack([b0, b1, b2], axis=1).reshape(-1).tobytes()
    return packed, scales


def unpack_int6(packed: bytes, count: int) -> np.ndarray:
    """Reference unpacker for round-trip verification."""
    arr = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    b0, b1, b2 = arr[:, 0], arr[:, 1], arr[:, 2]
    q0 = (b0 & 0x3F) - 32
    q1 = (((b0 >> 6) | ((b1 & 0x0F) << 2)) & 0x3F) - 32
    q2 = (((b1 >> 4) | ((b2 & 0x03) << 4)) & 0x3F) - 32
    q3 = ((b2 >> 2) & 0x3F) - 32
    return np.stack([q0, q1, q2, q3], axis=1).reshape(-1)[:count]
