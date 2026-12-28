import struct
import zlib
from typing import List

BXZ_MAGIC, BXZ_VERSION = b"BXZ1", 2
BXZ_HEADER = struct.Struct(">4sBBIII")
MODE_RLE, MODE_LZ77, MODE_RAW, MODE_ZLIB, MODE_ZSTD = 0, 1, 2, 3, 4


def _try_import_zstd():
    try:
        import zstandard as zstd  # type: ignore
        return zstd
    except ImportError:
        return None


def rle_zeros_encode(data: bytes) -> bytes:
    out = bytearray()
    n, i = len(data), 0
    while i < n:
        if data[i] == 0:
            run = 1
            while i + run < n and data[i + run] == 0 and run < 255:
                run += 1
            out.extend((0x00, run))
            i += run
        else:
            out.append(data[i])
            i += 1
    return bytes(out)


def rle_zeros_decode(stream: bytes, expected_len: int) -> bytes:
    out = bytearray()
    i, n = 0, len(stream)
    while i < n and len(out) < expected_len:
        b = stream[i]
        i += 1
        if b == 0x00:
            if i >= n:
                raise ValueError("Truncated BX-Zilip RLE run")
            run = stream[i]
            i += 1
            out.extend(b"\x00" * run)
        else:
            out.append(b)
    return bytes(out[:expected_len])


def bx_zilip_pack(payload: bytes, chunk_size: int = 262144, entropy: str = "zlib") -> bytes:
    zstd_mod = _try_import_zstd() if entropy == "zstd" else None
    zstd_comp = zstd_mod.ZstdCompressor(level=3) if zstd_mod is not None else None
    mode_code = {
        "bx": MODE_RLE,
        "zlib": MODE_ZLIB,
        "zstd": MODE_ZSTD if zstd_comp else MODE_ZLIB,
    }.get(entropy, MODE_ZLIB)
    chunks: List[bytes] = []
    for pos in range(0, len(payload), chunk_size):
        raw_chunk = payload[pos : pos + chunk_size]
        if entropy == "zstd" and zstd_comp is not None:
            body = zstd_comp.compress(raw_chunk)
            flags = MODE_ZSTD if len(body) < len(raw_chunk) else MODE_RAW
        elif entropy == "bx":
            body = rle_zeros_encode(raw_chunk)
            flags = MODE_RLE if len(body) < len(raw_chunk) else MODE_RAW
        else:
            body = zlib.compress(raw_chunk, level=3)
            flags = MODE_ZLIB if len(body) < len(raw_chunk) else MODE_RAW
        if flags == MODE_RAW:
            body = raw_chunk
        chunks.append(struct.pack(">BII", flags, len(raw_chunk), len(body)) + body)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = BXZ_HEADER.pack(BXZ_MAGIC, BXZ_VERSION, mode_code, len(payload), len(chunks), crc)
    return header + b"".join(chunks)


def bx_zilip_unpack(blob: bytes) -> bytes:
    if len(blob) < BXZ_HEADER.size:
        raise ValueError("Truncated BX-Zilip header")
    magic, ver, _mode, raw_len, chunk_count, expected_crc = BXZ_HEADER.unpack_from(blob, 0)
    if magic != BXZ_MAGIC or ver not in (1, 2):
        raise ValueError(f"Unsupported BX-Zilip header: {magic} v{ver}")
    zstd_mod = _try_import_zstd()
    zstd_decomp = zstd_mod.ZstdDecompressor() if zstd_mod is not None else None
    cursor, out = BXZ_HEADER.size, bytearray()
    for _ in range(chunk_count):
        if cursor + 9 > len(blob):
            raise ValueError("Truncated BX-Zilip chunk header")
        flags, raw_chunk_len, body_len = struct.unpack_from(">BII", blob, cursor)
        cursor += 9
        if cursor + body_len > len(blob):
            raise ValueError("Truncated BX-Zilip chunk body")
        body = blob[cursor : cursor + body_len]
        cursor += body_len
        if flags == MODE_RLE:
            chunk = rle_zeros_decode(body, raw_chunk_len)
        elif flags == MODE_RAW:
            chunk = body
        elif flags == MODE_ZLIB:
            chunk = zlib.decompress(body)
        elif flags == MODE_ZSTD:
            if zstd_decomp is None:
                raise RuntimeError("zstandard is required to unpack ZSTD chunks")
            chunk = zstd_decomp.decompress(body)
        else:
            raise ValueError(f"Unknown BX-Zilip chunk flag: {flags}")
        if len(chunk) != raw_chunk_len:
            raise ValueError("BX-Zilip chunk size mismatch")
        out.extend(chunk)
    payload = bytes(out[:raw_len])
    if (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
        raise ValueError("BX-Zilip CRC32 mismatch")
    return payload
