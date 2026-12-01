"""
Bit-for-bit identical multilingual character n-gram FNV-1a hasher and symmetric
per-row int8/int6 quantization helpers shared between Python training/export
and browser JS live inference (flavorEngine.js).
"""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Dict, Iterable, Tuple

import numpy as np

_CLEAN_ASCII_RE = re.compile(r"[^a-z\s'-]+")
_CLEAN_MULTI_RE = re.compile(r"[\s,.;:!?()\[\]{}\"'/\\|@#$%^&*+=~`<>]+")
_SPACE_RE = re.compile(r"\s+")


def fnv1a_32_utf8(s: str) -> int:
    """32-bit FNV-1a over UTF-8 bytes (bit-for-bit identical to JS TextEncoder fnv1a32Utf8)."""
    h = 2166136261
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


@lru_cache(maxsize=65536)
def _token_bucket_delta_256(raw: str) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    s = _CLEAN_MULTI_RE.sub(" ", raw.lower()).strip()
    if not s:
        return (), ()
    has_cjk = any(ord(c) >= 0x3000 for c in s)
    padded = f"^{s}$"
    n = len(padded)
    acc: Dict[int, float] = {}
    lens = (2, 3) if has_cjk else (3, 4)
    for gl in lens:
        if n < gl:
            continue
        for i in range(n - gl + 1):
            h = fnv1a_32_utf8(padded[i : i + gl])
            b = h & 255
            acc[b] = acc.get(b, 0.0) + (1.0 if (h & 256) else -1.0)
    return tuple(acc.keys()), tuple(acc.values())


def char_ngram_hash_256(tokens: Iterable[str], scale: float = 0.55) -> np.ndarray:
    """Hash multilingual ingredient/title tokens into 256 signed L2-normalized buckets."""
    vec = np.zeros(256, dtype=np.float32)
    any_hit = False
    for raw in tokens:
        if not raw:
            continue
        bs, vs = _token_bucket_delta_256(str(raw))
        if bs:
            any_hit = True
            for b, v in zip(bs, vs):
                vec[b] += v
    if any_hit:
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec *= (scale / norm)
    return vec


def pack_int8_rows(W: np.ndarray) -> Tuple[bytes, np.ndarray]:
    """
    Symmetric per-row int8 quantization ([-127..+127]) for zero-copy JS Int8Array decoding.
    W shape: [out_dim, in_dim].
    Returns (int8_bytes, float32_scales[out_dim]).
    """
    W = np.asarray(W, dtype=np.float32)
    max_abs = np.max(np.abs(W), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(W / scales[:, None]), -127, 127).astype(np.int8)
    return q.tobytes(), scales


def unpack_int8(packed: bytes, shape: Tuple[int, ...], scales: np.ndarray) -> np.ndarray:
    """Reference dequantizer for round-trip verification."""
    q = np.frombuffer(packed, dtype=np.int8).reshape(shape).astype(np.float32)
    return q * scales[:, None]


def pack_int6_rows(W: np.ndarray) -> Tuple[bytes, np.ndarray]:
    """Legacy symmetric per-row int6 quantization ([-31..+31]) with 4-to-3 bit packing."""
    W = np.asarray(W, dtype=np.float32)
    max_abs = np.max(np.abs(W), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 31.0, 1.0).astype(np.float32)
    q = np.clip(np.round(W / scales[:, None]), -31, 31).astype(np.int32)
    u = (q + 32).reshape(-1)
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
    """Reference int6 unpacker for round-trip verification."""
    arr = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    b0, b1, b2 = arr[:, 0], arr[:, 1], arr[:, 2]
    q0 = (b0 & 0x3F) - 32
    q1 = (((b0 >> 6) | ((b1 & 0x0F) << 2)) & 0x3F) - 32
    q2 = (((b1 >> 4) | ((b2 & 0x03) << 4)) & 0x3F) - 32
    q3 = ((b2 >> 2) & 0x3F) - 32
    return np.stack([q0, q1, q2, q3], axis=1).reshape(-1)[:count]
