import math
import struct
from typing import List, Tuple

import cv2
import numpy as np
from bx_zilip import bx_zilip_pack, bx_zilip_unpack

BXVC_MAGIC, BXVC_VERSION = b"BXVC", 5
BXVC_HEADER = struct.Struct(">4sBBHIII")
SPARSE_MAGIC, EOB_TOKEN = b"BXSP", 0xFFFF

DCT_SIZE = 16
BLOCK_COEFFS = DCT_SIZE * DCT_SIZE

_TOKEN_BH = struct.Struct(">Bh")
_TOKEN_H = struct.Struct(">H")
_PLANE_HDR = struct.Struct(">4sHH")


def _build_zigzag_16x16() -> np.ndarray:
    coords = [(r + c, c if (r + c) % 2 == 0 else -c, r, c)
              for r in range(DCT_SIZE) for c in range(DCT_SIZE)]
    coords.sort()
    idx = np.array([r * DCT_SIZE + c for _, _, r, c in coords], dtype=np.int32)
    if idx.size != BLOCK_COEFFS or len(set(idx.tolist())) != BLOCK_COEFFS:
        raise RuntimeError("Invalid 16x16 zig-zag permutation")
    return idx


ZIGZAG_IDX = _build_zigzag_16x16()

JPEG_LUMA_Q = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)

BASE_Q16 = cv2.resize(
    JPEG_LUMA_Q, (DCT_SIZE, DCT_SIZE), interpolation=cv2.INTER_LINEAR
).astype(np.float32)


def _build_dct_matrix_16x16() -> np.ndarray:
    n = np.arange(DCT_SIZE, dtype=np.float32)[:, None]
    k = np.arange(DCT_SIZE, dtype=np.float32)[None, :]
    mat = np.cos(((2.0 * n + 1.0) * k * math.pi) / (2.0 * DCT_SIZE)) * math.sqrt(2.0 / DCT_SIZE)
    mat[:, 0] = math.sqrt(1.0 / DCT_SIZE)
    return mat.T


DCT16 = _build_dct_matrix_16x16()
DCT16_T = DCT16.T


def q_matrix_for_qp(qp: int, tune: str = "ssim") -> np.ndarray:
    scale = max(0.15, 2.0 ** ((qp - 24) / 8.0))
    q = BASE_Q16.copy()
    if tune == "psnr":
        q[0, 0] *= 0.80
        q[:6, :6] *= 0.85
    elif tune == "ssim":
        q[8:, 8:] *= 1.15
    return np.clip(np.round(q * scale), 1.0, 255.0).astype(np.float32)


FIXED_Q_TABLE = {
    (qp, tune): (q_matrix_for_qp(qp, tune), (1.0 / q_matrix_for_qp(qp, tune)).astype(np.float32))
    for tune in ("psnr", "ssim")
    for qp in range(0, 52)
}


def get_q_pair(qp: int, tune: str = "ssim") -> Tuple[np.ndarray, np.ndarray]:
    key = (max(0, min(51, int(qp))), tune if tune in ("psnr", "ssim") else "ssim")
    return FIXED_Q_TABLE[key]


def dct_quantize_fast(plane: np.ndarray, inv_qmat: np.ndarray) -> np.ndarray:
    h, w = plane.shape
    ny, nx = h // DCT_SIZE, w // DCT_SIZE
    if ny == 0 or nx == 0:
        raise ValueError(f"Plane dimensions {plane.shape} must be >= {DCT_SIZE}x{DCT_SIZE}")
    trimmed = plane[: ny * DCT_SIZE, : nx * DCT_SIZE]
    blocks = trimmed.reshape(ny, DCT_SIZE, nx, DCT_SIZE).transpose(0, 2, 1, 3).astype(np.float32) - 128.0
    coeffs = (DCT16 @ blocks) @ DCT16_T
    q_coeffs = np.clip(np.rint(coeffs * inv_qmat), -2048, 2047).astype(np.int16)
    return q_coeffs.transpose(0, 2, 1, 3).reshape(ny * DCT_SIZE, nx * DCT_SIZE)


def dequant_idct_fast(qplane: np.ndarray, qmat: np.ndarray) -> np.ndarray:
    h, w = qplane.shape
    ny, nx = h // DCT_SIZE, w // DCT_SIZE
    if ny == 0 or nx == 0:
        raise ValueError(f"Plane dimensions {qplane.shape} must be >= {DCT_SIZE}x{DCT_SIZE}")
    blocks = qplane.reshape(ny, DCT_SIZE, nx, DCT_SIZE).transpose(0, 2, 1, 3).astype(np.float32) * qmat
    rec = (DCT16_T @ blocks) @ DCT16 + 128.0
    return np.clip(np.rint(rec.transpose(0, 2, 1, 3).reshape(ny * DCT_SIZE, nx * DCT_SIZE)), 0, 255).astype(np.uint8)


def deblock_16x16_edges(plane: np.ndarray, strength: float = 0.2) -> np.ndarray:
    if strength <= 0.0:
        return plane
    img = plane.astype(np.float32)
    smoothed = cv2.bilateralFilter(plane, d=5, sigmaColor=14.0, sigmaSpace=3.0).astype(np.float32)
    mask = np.zeros_like(img, dtype=np.float32)
    h, w = img.shape
    for y in range(DCT_SIZE, h, DCT_SIZE):
        mask[max(0, y - 1) : min(h, y + 1), :] = 1.0
    for x in range(DCT_SIZE, w, DCT_SIZE):
        mask[:, max(0, x - 1) : min(w, x + 1)] = 1.0
    return np.clip(np.round(img * (1.0 - strength * mask) + smoothed * (strength * mask)), 0, 255).astype(np.uint8)


def encode_sparse_dct_plane(qplane: np.ndarray) -> bytes:
    h, w = qplane.shape
    ny, nx = h // DCT_SIZE, w // DCT_SIZE
    n_blocks = ny * nx
    out = bytearray(_PLANE_HDR.pack(SPARSE_MAGIC, ny, nx))
    eob_bytes = _TOKEN_H.pack(EOB_TOKEN)
    if not np.any(qplane):
        out.extend(eob_bytes * n_blocks)
        return bytes(out)
    blocks = qplane.reshape(ny, DCT_SIZE, nx, DCT_SIZE).transpose(0, 2, 1, 3).reshape(n_blocks, BLOCK_COEFFS)
    zz = blocks[:, ZIGZAG_IDX]
    pack_bh = _TOKEN_BH.pack
    extend = out.extend
    for row in zz.tolist():
        last_nz = -1
        for i in range(BLOCK_COEFFS - 1, -1, -1):
            if row[i] != 0:
                last_nz = i
                break
        if last_nz < 0:
            extend(eob_bytes)
            continue
        run = 0
        for i in range(last_nz + 1):
            val = row[i]
            if val == 0:
                run += 1
            else:
                while run > 255:
                    extend(pack_bh(255, 0))
                    run -= 255
                if val < -32767:
                    val = -32767
                elif val > 32767:
                    val = 32767
                extend(pack_bh(run, val))
                run = 0
        extend(eob_bytes)
    return bytes(out)


def decode_sparse_dct_plane(blob: bytes) -> np.ndarray:
    if len(blob) < 8:
        raise ValueError("Truncated BXSP plane header")
    magic, ny, nx = _PLANE_HDR.unpack_from(blob, 0)
    if magic != SPARSE_MAGIC:
        raise ValueError("Invalid BXSP plane header")
    cursor, n_blocks = 8, ny * nx
    zz = np.zeros((n_blocks, BLOCK_COEFFS), dtype=np.int16)
    blob_len = len(blob)
    for b in range(n_blocks):
        pos = 0
        while pos < BLOCK_COEFFS and cursor + 2 <= blob_len:
            peek = _TOKEN_H.unpack_from(blob, cursor)[0]
            if peek == EOB_TOKEN:
                cursor += 2
                break
            if cursor + 3 > blob_len:
                raise ValueError("Truncated BXSP run-value token")
            run, val = _TOKEN_BH.unpack_from(blob, cursor)
            cursor += 3
            if run == 255 and val == 0:
                pos = min(BLOCK_COEFFS, pos + 255)
                continue
            pos += run
            if pos < BLOCK_COEFFS:
                zz[b, pos] = val
                pos += 1
    blocks = np.zeros((n_blocks, BLOCK_COEFFS), dtype=np.int16)
    blocks[:, ZIGZAG_IDX] = zz
    return blocks.reshape(ny, nx, DCT_SIZE, DCT_SIZE).transpose(0, 2, 1, 3).reshape(ny * DCT_SIZE, nx * DCT_SIZE)


def pack_frame_planes_sparse(q_planes: List[np.ndarray], entropy: str = "zlib") -> bytes:
    encoded_planes = [encode_sparse_dct_plane(p) for p in q_planes]
    lengths = struct.pack(">III", *(len(e) for e in encoded_planes))
    return bx_zilip_pack(lengths + b"".join(encoded_planes), chunk_size=262144, entropy=entropy)


def unpack_frame_planes_sparse(pkt: bytes) -> List[np.ndarray]:
    payload = bx_zilip_unpack(pkt)
    if len(payload) < 12:
        raise ValueError("Truncated BXSP frame plane lengths")
    l0, l1, l2 = struct.unpack_from(">III", payload, 0)
    cur, planes = 12, []
    for ln in (l0, l1, l2):
        if cur + ln > len(payload):
            raise ValueError("Truncated BXSP encoded plane")
        planes.append(decode_sparse_dct_plane(payload[cur : cur + ln]))
        cur += ln
    return planes
