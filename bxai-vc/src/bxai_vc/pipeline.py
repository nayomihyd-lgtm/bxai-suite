import argparse
import json
import math
import os
import struct
import subprocess
import tempfile
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from bx_codec import (
    BXVC_HEADER,
    BXVC_MAGIC,
    BXVC_VERSION,
    DCT_SIZE,
    dct_quantize_fast,
    deblock_16x16_edges,
    dequant_idct_fast,
    get_q_pair,
    pack_frame_planes_sparse,
    unpack_frame_planes_sparse,
)

__version__ = "0.5.8"

DEFAULT_SOURCE = Path("/content/InShot_20261222_092112351.mp4")
DEFAULT_WORK = Path("/content/bxai_v058_run")

CONTENT_CLASSES = (
    "camera", "screen", "synthetic", "animation",
    "high_motion", "low_light", "text_heavy", "mixed",
)
PSNR_MAX_REF = 55.0
ENTROPY_MAX_THEORETICAL = 8.0
TEXTURE_VARIANCE_THRESHOLD = 80.0
BLOCK_SIZE = 64
DNA_BIT_WIDTH = 16
RESOLVER_SLOTS = 1 << DNA_BIT_WIDTH
CS_ENTROPY_WEIGHT = 0.35
CS_DETAIL_WEIGHT = 0.25
CS_GRADIENT_WEIGHT = 0.20
CS_EDGE_WEIGHT = 0.20


def safe_float(value: Any, default: float = 0.0, precision: int = 4) -> float:
    try:
        if value is None:
            return default
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return round(result, precision)
    except (TypeError, ValueError):
        return default


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".bxai", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


@dataclass
class FrameGenome:
    entropy: float = 0.0
    edge_density: float = 0.0
    texture_density: float = 0.0
    color_complexity: float = 0.0
    gradient_smoothness: float = 0.0
    detail_density: float = 0.0
    compressibility_score: float = 0.0
    content_profile: str = "mixed"
    text_probability: float = 0.0
    screenshot_probability: float = 0.0
    motion_mse: float = 0.0
    block_count: int = 0


class FrameAnalyzer:
    @staticmethod
    def compute_entropy(gray: np.ndarray) -> float:
        try:
            hist = np.bincount(gray.astype(np.uint8).flat, minlength=256).astype(np.float32)
            total = hist.sum()
            if total <= 0:
                return 0.0
            prob = hist[hist > 0] / total
            return safe_float(-np.sum(prob * np.log2(prob)))
        except Exception:
            return 0.0

    @staticmethod
    def compute_edge_density(gray: np.ndarray) -> float:
        try:
            gy, gx = np.gradient(gray.astype(np.float32))
            mag = np.hypot(gx, gy)
            threshold = np.mean(mag)
            if threshold <= 0:
                return 0.0
            return safe_float(np.sum(mag > threshold) / mag.size)
        except Exception:
            return 0.0

    @staticmethod
    def compute_texture_density(gray: np.ndarray) -> float:
        try:
            h, w = gray.shape
            bs = BLOCK_SIZE
            h_trim = (h // bs) * bs
            w_trim = (w // bs) * bs
            if h_trim == 0 or w_trim == 0:
                return 0.0
            g = gray[:h_trim, :w_trim].astype(np.float32)
            blocks = g.reshape(h_trim // bs, bs, w_trim // bs, bs)
            variances = blocks.var(axis=(1, 3))
            textured = float(np.sum(variances > TEXTURE_VARIANCE_THRESHOLD))
            total = float(variances.size)
            return safe_float(clamp(textured / total)) if total > 0 else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def compute_gradient_smoothness(gray: np.ndarray) -> float:
        try:
            gy, gx = np.gradient(gray.astype(np.float32))
            grad_std = np.std(np.hypot(gx, gy))
            return safe_float(max(0.0, 1.0 - min(1.0, grad_std / 128.0)))
        except Exception:
            return 0.0

    @staticmethod
    def compute_detail_density(gray: np.ndarray) -> float:
        try:
            arr = gray.astype(np.float32)
            lap = np.hypot(*np.gradient(arr))
            threshold = np.std(lap) * 2
            detail_pixels = np.sum(np.abs(lap) > threshold)
            return safe_float(min(1.0, detail_pixels / max(1, arr.size) * 5))
        except Exception:
            return 0.0

    @staticmethod
    def compute_color_complexity(frame_bgr: np.ndarray) -> float:
        try:
            h, w = frame_bgr.shape[:2]
            if h * w > 1_000_000:
                scale = min(512 / max(h, w), 1.0)
                frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
            q = (frame_bgr // 16).astype(np.uint8)
            codes = (
                q[:, :, 0].astype(np.int32) * 256
                + q[:, :, 1].astype(np.int32) * 16
                + q[:, :, 2].astype(np.int32)
            )
            unique = np.unique(codes).size
            complexity = min(unique / 256.0, 1.0)
            if complexity > 0:
                complexity = math.log(1 + complexity * 9) / math.log(10)
            return safe_float(clamp(complexity))
        except Exception:
            return 0.0

    @staticmethod
    def compute_compressibility(entropy: float, edge_density: float,
                                detail_density: float, gradient_smoothness: float) -> float:
        entropy_norm = clamp(entropy / ENTROPY_MAX_THEORETICAL)
        score = (
            (1.0 - entropy_norm) * CS_ENTROPY_WEIGHT
            + (1.0 - clamp(detail_density)) * CS_DETAIL_WEIGHT
            + clamp(gradient_smoothness) * CS_GRADIENT_WEIGHT
            + (1.0 - clamp(edge_density)) * CS_EDGE_WEIGHT
        )
        return safe_float(clamp(score))

    @staticmethod
    def detect_profile(entropy: float, edge_density: float, texture_density: float,
                       color_complexity: float, text_prob: float,
                       screenshot_prob: float) -> str:
        e = clamp(entropy / ENTROPY_MAX_THEORETICAL)
        if entropy < 1.5 and texture_density < 0.15 and edge_density < 0.12:
            return "synthetic"
        scores = {
            "camera":     e * 0.35 + texture_density * 0.35 + edge_density * 0.20 + color_complexity * 0.10,
            "animation":  (1.0 - e) * 0.30 + color_complexity * 0.25 + texture_density * 0.20 + edge_density * 0.25,
            "screen":     (1.0 - e) * 0.30 + edge_density * 0.40 + (1.0 - color_complexity) * 0.30,
            "text_heavy": text_prob * 0.70 + edge_density * 0.20 + (1.0 - color_complexity) * 0.10,
            "mixed":      0.25,
        }
        return max(scores, key=scores.get)

    def analyze(self, frame_bgr: np.ndarray, prev_gray: Optional[np.ndarray] = None) -> FrameGenome:
        try:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if gray.shape[0] * gray.shape[1] > 512 * 512:
                gray = cv2.resize(gray, (512, int(512 * gray.shape[0] / gray.shape[1])))
            entropy = self.compute_entropy(gray)
            edge_density = self.compute_edge_density(gray)
            texture_density = self.compute_texture_density(gray)
            color_complexity = self.compute_color_complexity(frame_bgr)
            gradient_smoothness = self.compute_gradient_smoothness(gray)
            detail_density = self.compute_detail_density(gray)
            compressibility = self.compute_compressibility(
                entropy, edge_density, detail_density, gradient_smoothness)
            text_prob = clamp((edge_density * 0.5 + entropy / 8.0 * 0.3) * (1.0 - color_complexity) * 1.5)
            screenshot_prob = clamp((1.0 - entropy / 8.0) * 0.5 + edge_density * 0.3 + (1.0 - texture_density) * 0.2)
            profile = self.detect_profile(
                entropy, edge_density, texture_density, color_complexity, text_prob, screenshot_prob)
            motion_mse = 0.0
            if prev_gray is not None and prev_gray.shape == gray.shape:
                motion_mse = safe_float(float(np.mean((gray - prev_gray) ** 2)))
            return FrameGenome(
                entropy=entropy, edge_density=edge_density,
                texture_density=texture_density, color_complexity=color_complexity,
                gradient_smoothness=gradient_smoothness, detail_density=detail_density,
                compressibility_score=compressibility, content_profile=profile,
                text_probability=text_prob, screenshot_probability=screenshot_prob,
                motion_mse=motion_mse,
                block_count=(gray.shape[0] // BLOCK_SIZE) * (gray.shape[1] // BLOCK_SIZE),
            )
        except Exception:
            return FrameGenome()


class VideoPolicyEngine:
    COMPRESSION_MATRIX = {
        "camera":       (24, 27, 30, "normal"),
        "screen":       (14, 16, 15, "low_ringing"),
        "synthetic":    (0,  0,  1,  "passthrough"),
        "animation":    (20, 23, 24, "normal"),
        "high_motion":  (28, 30, 60, "normal"),
        "low_light":    (22, 26, 30, "normal"),
        "text_heavy":   (12, 14, 15, "low_ringing"),
        "mixed":        (24, 27, 30, "normal"),
    }

    QUALITY_RULES = [
        (lambda g: g.content_profile == "synthetic", (0, 0, 1, "passthrough")),
        (lambda g: g.text_probability > 0.7,         (12, 14, 15, "low_ringing")),
        (lambda g: g.screenshot_probability > 0.7,   (14, 16, 15, "low_ringing")),
        (lambda g: (g.compressibility_score > 0.75
                    and g.content_profile not in ("camera", "mixed", "animation")
                    and g.edge_density < 0.25),      (20, 22, 30, "normal")),
        (lambda g: (g.compressibility_score < 0.3
                    and g.content_profile not in ("camera", "mixed", "animation")),
                                                     (28, 30, 60, "normal")),
    ]

    @classmethod
    def select(cls, genome: FrameGenome, base_qp: int,
               velocity_mode: str = "balance",
               is_intra: bool = False,
               chroma_offset: int = 3) -> Dict[str, Any]:
        if genome.content_profile == "synthetic":
            return {
                "qp_y": 0, "qp_c": 0, "gop": 1, "mode": "passthrough",
                "policy_id": CONTENT_CLASSES.index("synthetic"),
                "content_profile": "synthetic",
            }

        qp_y, qp_c, gop, mode = cls.COMPRESSION_MATRIX.get(
            genome.content_profile, (24, 27, 30, "normal")
        )
        for condition, override in cls.QUALITY_RULES:
            if condition(genome):
                qp_y, qp_c, gop, mode = override
                break

        qp_c = max(qp_c, qp_y + max(0, int(chroma_offset)))
        qp_y_i = max(14, qp_y - 4)
        qp_c_i = max(16, qp_c - 2)
        qp_y_p = min(36, qp_y)
        qp_c_p = min(42, qp_c)

        if velocity_mode == "quality":
            qp_y_i = max(8, qp_y_i - 4);  qp_c_i = max(10, qp_c_i - 3)
            qp_y_p = max(8, qp_y_p - 4);  qp_c_p = max(10, qp_c_p - 3)
        elif velocity_mode == "compression":
            qp_y_i = min(40, qp_y_i + 4); qp_c_i = min(42, qp_c_i + 4)
            qp_y_p = min(40, qp_y_p + 4); qp_c_p = min(42, qp_c_p + 4)

        policy_id = min(15, CONTENT_CLASSES.index(genome.content_profile)
                        if genome.content_profile in CONTENT_CLASSES else 7)
        return {
            "qp_y": max(0, min(51, qp_y_i if is_intra else qp_y_p)),
            "qp_c": max(0, min(51, qp_c_i if is_intra else qp_c_p)),
            "gop": max(1, gop),
            "mode": mode,
            "policy_id": policy_id,
            "content_profile": genome.content_profile,
        }


def make_binary_dna(
    frame_idx: int,
    is_intra: bool,
    content_profile: str,
    motion_level: int,
    compressibility_bin: int,
    policy_id: int,
    guarded: bool,
) -> Tuple[str, int]:
    content_idx = CONTENT_CLASSES.index(content_profile) if content_profile in CONTENT_CLASSES else 7
    key = (
        ((content_idx & 0xF) << 12)
        | ((max(0, min(3, motion_level)) & 0x3) << 10)
        | ((max(0, min(3, compressibility_bin)) & 0x3) << 8)
        | ((max(0, min(15, policy_id)) & 0xF) << 4)
        | ((1 if guarded else 0) << 3)
        | ((1 if is_intra else 0) << 2)
        | (frame_idx & 0x3)
    ) & 0xFFFF
    return f"{key:016b}", key


def hamming_confidence(dna_a: str, dna_b: str) -> float:
    if not dna_a or len(dna_a) != len(dna_b):
        return 1.0
    diff = sum(c1 != c2 for c1, c2 in zip(dna_a, dna_b))
    return round(1.0 - (diff / len(dna_a)), 4)


class BXAIResolverStore:
    def __init__(self) -> None:
        self.slots: List[Optional[Dict[str, Any]]] = [None] * RESOLVER_SLOTS
        self.active_keys = 0
        self.hits = 0

    def lookup(self, key: int) -> Optional[Dict[str, Any]]:
        entry = self.slots[key & 0xFFFF]
        if entry is not None:
            self.hits += 1
        return entry

    def store(self, key: int, record: Dict[str, Any]) -> None:
        idx = key & 0xFFFF
        if self.slots[idx] is None:
            self.active_keys += 1
        self.slots[idx] = record


def apply_o1_zones(
    ycrcb: np.ndarray,
    dpb_ycrcb: Optional[np.ndarray],
    resolver: BXAIResolverStore,
    content_profile: str,
    policy_id: int,
    comp_bin: int,
    is_intra: bool,
    zone_skip_mse: float = 18.0,
) -> Tuple[np.ndarray, int, int]:
    if is_intra or dpb_ycrcb is None or zone_skip_mse <= 0.0:
        return ycrcb, 0, 0
    h, w = ycrcb.shape[:2]
    zs = BLOCK_SIZE
    ny, nx = h // zs, w // zs
    if ny == 0 or nx == 0:
        return ycrcb, 0, 0

    out = ycrcb.copy()
    cur_z = ycrcb[: ny * zs, : nx * zs, 0].reshape(ny, zs, nx, zs).transpose(0, 2, 1, 3).astype(np.float32)
    ref_z = dpb_ycrcb[: ny * zs, : nx * zs, 0].reshape(ny, zs, nx, zs).transpose(0, 2, 1, 3).astype(np.float32)
    zone_mse = np.mean((cur_z - ref_z) ** 2, axis=(2, 3))

    skipped = 0
    total = ny * nx
    for zy in range(ny):
        for zx in range(nx):
            mse = float(zone_mse[zy, zx])
            motion_lvl = 0 if mse < zone_skip_mse else (1 if mse < 120.0 else (2 if mse < 400.0 else 3))
            _, zkey = make_binary_dna(
                zy * nx + zx, False, content_profile, motion_lvl, comp_bin, policy_id, False
            )
            cached = resolver.lookup(zkey)
            if mse < zone_skip_mse and cached is not None:
                y0, x0 = zy * zs, zx * zs
                out[y0 : y0 + zs, x0 : x0 + zs] = dpb_ycrcb[y0 : y0 + zs, x0 : x0 + zs]
                skipped += 1
            else:
                resolver.store(zkey, {"profile": content_profile, "motion": motion_lvl})
    return out, skipped, total


@dataclass
class BxaiAuditRecord:
    trace_id: str
    frame_idx: int
    frame_type: str
    rule_id: str
    binary_dna: str
    dna_key_int: int
    qp_y: int
    qp_c: int
    confidence: float
    corrected: bool
    dpb_guarded: bool
    o1_zone_hits: int
    o1_zones_skipped: int
    pkt_bytes: int
    content_profile: str = "mixed"
    policy_mode: str = "normal"


class BufferedFastAuditWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: List[str] = []
        self.guards = self.i_frames = self.p_frames = self.zone_skips = 0

    def log(self, rec: BxaiAuditRecord) -> None:
        self.guards += int(rec.dpb_guarded)
        if rec.frame_type == "I":
            self.i_frames += 1
        else:
            self.p_frames += 1
        self.zone_skips += rec.o1_zones_skipped
        self.records.append(json.dumps(asdict(rec)))

    def flush(self) -> None:
        atomic_write(
            self.path,
            ("\n".join(self.records) + ("\n" if self.records else "")).encode("utf-8"),
        )


def fast_psnr_ssim(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(diff * diff))
    psnr = PSNR_MAX_REF if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)
    ga = cv2.cvtColor(a[::4, ::4], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b[::4, ::4], cv2.COLOR_BGR2GRAY).astype(np.float32)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_a, mu_b = cv2.GaussianBlur(ga, (7, 7), 1.5), cv2.GaussianBlur(gb, (7, 7), 1.5)
    s_aa = cv2.GaussianBlur(ga * ga, (7, 7), 1.5) - mu_a * mu_a
    s_bb = cv2.GaussianBlur(gb * gb, (7, 7), 1.5) - mu_b * mu_b
    s_ab = cv2.GaussianBlur(ga * gb, (7, 7), 1.5) - mu_a * mu_b
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / np.maximum(
        (mu_a * mu_a + mu_b * mu_b + c1) * (s_aa + s_bb + c2), 1e-12
    )
    return safe_float(psnr), safe_float(float(np.mean(ssim_map)))


def _run_cmd(cmd: List[str], cwd: Optional[Path] = None) -> Tuple[bool, str]:
    p = subprocess.run(
        cmd, cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    return p.returncode == 0, (p.stdout + p.stderr).strip()


def validate_media_input(source_mp4: Path, work_dir: Optional[Path] = None) -> Path:
    src = Path(source_mp4)
    if src.exists() and src.stat().st_size >= 1024:
        ok, _ = _run_cmd(["ffprobe", "-v", "error", "-i", str(src)])
        if ok:
            return src
    raise RuntimeError(f"Missing or corrupt source MP4: {src}")


def _probe_media_info(media_path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"duration_sec": 0.0, "has_audio": False, "nb_frames": 0}
    ok_fmt, out_fmt = _run_cmd([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(media_path),
    ])
    if ok_fmt and out_fmt.strip():
        info["duration_sec"] = safe_float(out_fmt.strip().splitlines()[0], default=0.0, precision=3)
    ok_aud, out_aud = _run_cmd([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(media_path),
    ])
    info["has_audio"] = bool(ok_aud and "audio" in out_aud)
    ok_cnt, out_cnt = _run_cmd([
        "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(media_path),
    ])
    if ok_cnt and out_cnt.strip():
        try:
            info["nb_frames"] = int(out_cnt.strip().splitlines()[0].split(",")[0])
        except ValueError:
            info["nb_frames"] = 0
    return info


def _decode_planes_to_ycrcb(q_planes, qp_y, qp_c, tune, deblock_strength, is_intra):
    q_y, _ = get_q_pair(qp_y, tune)
    q_c, _ = get_q_pair(qp_c, tune)
    rec_y = dequant_idct_fast(q_planes[0], q_y)
    rec_cr = dequant_idct_fast(q_planes[1], q_c)
    rec_cb = dequant_idct_fast(q_planes[2], q_c)
    if is_intra and deblock_strength > 0.0:
        rec_y = deblock_16x16_edges(rec_y, strength=deblock_strength)
    return np.stack([rec_y, rec_cr, rec_cb], axis=2)


def _stitch_stream(
    frames,
    audio_source,
    out_mp4,
    fps,
    w,
    h,
    expected_duration_sec: float = 0.0,
    has_source_audio: bool = False,
    strict_cap: bool = False,
):
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-i", str(audio_source),
        "-map", "0:v:0",
    ]
    if has_source_audio:
        cmd += ["-map", "1:a:0?", "-af", "aresample=async=1:first_pts=0", "-c:a", "aac", "-b:a", "128k"]
    cmd += [
        "-c:v", "libx264", "-crf", "18", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]
    if strict_cap and expected_duration_sec > 0.0:
        cmd += ["-t", f"{expected_duration_sec:.3f}"]
    cmd += [str(out_mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg stitch failed: {err.decode('utf-8', errors='replace')}")
    except Exception:
        proc.kill()
        raise


def run_bxai_suite(
    source_mp4: Path = DEFAULT_SOURCE,
    work_dir: Path = DEFAULT_WORK,
    fps: float = 30.0,
    scale_width: int = 720,
    base_qp: int = 24,
    chroma_offset: int = 3,
    deblock_strength: float = 0.2,
    tune: str = "ssim",
    entropy: str = "zlib",
    gop_size: int = 12,
    max_frames: int = 0,
    metric_stride: int = 4,
    velocity_mode: str = "balance",
    enable_content_genome: bool = True,
    analysis_stride: int = 4,
    enable_o1_zones: bool = True,
    zone_skip_mse: float = 18.0,
    verify_roundtrip: bool = True,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    valid_source = validate_media_input(Path(source_mp4), work_dir=work_dir)
    src_meta = _probe_media_info(valid_source)
    cfr_path = work_dir / "source_cfr.mp4"

    cap = cv2.VideoCapture(str(valid_source))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1080
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1920
    cap.release()

    w = max(DCT_SIZE, (scale_width // DCT_SIZE) * DCT_SIZE)
    h = max(DCT_SIZE, (int(round(src_h * (w / max(src_w, 1)))) // DCT_SIZE) * DCT_SIZE)

    ok, err = _run_cmd([
        "ffmpeg", "-y", "-i", str(valid_source),
        "-vf", f"fps={fps},scale={w}:{h}:flags=bilinear",
        "-c:v", "libx264", "-crf", "18", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-an", str(cfr_path),
    ])
    if not ok:
        raise RuntimeError(f"FFmpeg CFR failed: {err}")

    t_enc0 = time.perf_counter()
    analyzer = FrameAnalyzer()
    policy_engine = VideoPolicyEngine()
    resolver = BXAIResolverStore()
    audit = BufferedFastAuditWriter(work_dir / "bxai_audit.jsonl")

    cap = cv2.VideoCapture(str(cfr_path))
    dpb_ycrcb: Optional[np.ndarray] = None
    prev_dna = ""
    prev_gray: Optional[np.ndarray] = None
    last_genome: Optional[FrameGenome] = None
    packets: List[bytes] = []
    rec_cache: List[np.ndarray] = []
    frame_idx = 0
    analysis_runs = 0
    profile_counts: Dict[str, int] = {}
    gop_history: List[int] = []
    total_zones_skipped = 0

    effective_max_frames = int(max_frames) if (max_frames is not None and int(max_frames) > 0) else 0
    while effective_max_frames == 0 or frame_idx < effective_max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        luma = float(np.mean(ycrcb[:, :, 0]))
        is_black = 1 if luma < 8.0 else 0

        genome = FrameGenome()
        if enable_content_genome:
            if last_genome is None or (frame_idx % max(1, analysis_stride) == 0):
                genome = analyzer.analyze(bgr, prev_gray)
                last_genome = genome
                prev_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                analysis_runs += 1
            else:
                genome = last_genome

        profile_counts[genome.content_profile] = profile_counts.get(genome.content_profile, 0) + 1

        policy_pre = policy_engine.select(genome, base_qp, velocity_mode, is_intra=False, chroma_offset=chroma_offset)
        policy_gop = int(policy_pre["gop"]) if genome.content_profile != "synthetic" else gop_size
        effective_gop_size = max(1, min(gop_size * 2, policy_gop)) if policy_gop > 1 else gop_size
        gop_history.append(effective_gop_size)

        if dpb_ycrcb is None or (frame_idx % effective_gop_size == 0):
            is_intra = True
            delta_mse = 0.0
            motion_bucket = 0
        else:
            diff = ycrcb.astype(np.float32) - dpb_ycrcb.astype(np.float32)
            delta_mse = float(np.mean(diff * diff))
            is_intra = delta_mse > 750.0
            motion_bucket = 3 if is_intra else min(2, int(delta_mse // 250.0))

        policy = policy_engine.select(genome, base_qp, velocity_mode, is_intra=is_intra, chroma_offset=chroma_offset)
        qp_y = int(policy["qp_y"])
        qp_c = int(policy["qp_c"])
        policy_mode = str(policy["mode"])
        policy_id = int(policy["policy_id"])
        comp_bin = int(clamp(genome.compressibility_score * 4, 0, 3))

        zone_hits_before = resolver.hits
        zone_input, zones_skipped, _ = (
            apply_o1_zones(
                ycrcb, dpb_ycrcb, resolver, genome.content_profile,
                policy_id, comp_bin, is_intra, zone_skip_mse=zone_skip_mse,
            )
            if enable_o1_zones else (ycrcb, 0, 0)
        )
        total_zones_skipped += zones_skipped

        if is_intra or dpb_ycrcb is None:
            target = zone_input
        else:
            target = np.clip(
                zone_input.astype(np.float32) - dpb_ycrcb.astype(np.float32) + 128.0, 0, 255
            ).astype(np.uint8)

        _, inv_q_y = get_q_pair(qp_y, tune)
        _, inv_q_c = get_q_pair(qp_c, tune)
        q_planes = [
            dct_quantize_fast(target[:, :, 0], inv_q_y),
            dct_quantize_fast(target[:, :, 1], inv_q_c),
            dct_quantize_fast(target[:, :, 2], inv_q_c),
        ]
        packed = pack_frame_planes_sparse(q_planes, entropy=entropy)
        rec_target = _decode_planes_to_ycrcb(q_planes, qp_y, qp_c, tune, deblock_strength, is_intra)
        if is_intra or dpb_ycrcb is None:
            rec_ycrcb, fcode = rec_target, 0
        else:
            rec_ycrcb = np.clip(
                dpb_ycrcb.astype(np.int16) + rec_target.astype(np.int16) - 128, 0, 255
            ).astype(np.uint8)
            fcode = 1

        guarded = False
        if is_black and dpb_ycrcb is not None:
            rec_ycrcb, guarded = dpb_ycrcb.copy(), True
        dpb_ycrcb = rec_ycrcb
        if not verify_roundtrip:
            rec_cache.append(rec_ycrcb)

        dna, dna_key = make_binary_dna(
            frame_idx, is_intra, genome.content_profile,
            motion_bucket, comp_bin, policy_id, guarded
        )
        conf = hamming_confidence(prev_dna, dna) if prev_dna else 1.0
        prev_dna = dna

        pkt_hdr = struct.pack(">BBBI", fcode, qp_y, qp_c, len(packed))
        packets.append(pkt_hdr + packed)
        audit.log(
            BxaiAuditRecord(
                trace_id=f"BXAI-{frame_idx:06d}",
                frame_idx=frame_idx,
                frame_type="I" if is_intra else "P",
                rule_id=f"RULE_{genome.content_profile.upper()}",
                binary_dna=dna,
                dna_key_int=dna_key,
                qp_y=qp_y,
                qp_c=qp_c,
                confidence=conf,
                corrected=False,
                dpb_guarded=guarded,
                o1_zone_hits=resolver.hits - zone_hits_before,
                o1_zones_skipped=zones_skipped,
                pkt_bytes=len(pkt_hdr) + len(packed),
                content_profile=genome.content_profile,
                policy_mode=policy_mode,
            )
        )
        frame_idx += 1

    cap.release()
    audit.flush()
    encode_sec = time.perf_counter() - t_enc0

    body = b"".join(packets)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    bxvc_path = work_dir / "output_v058.bxvc"
    header = BXVC_HEADER.pack(BXVC_MAGIC, BXVC_VERSION, base_qp, int(round(fps * 10)), w, h, frame_idx)
    atomic_write(bxvc_path, header + body + struct.pack(">I", crc))

    t_dec0 = time.perf_counter()
    decoded_bgr: List[np.ndarray] = []
    if verify_roundtrip:
        cursor, dec_ycrcb = 0, None
        for _ in range(frame_idx):
            fcode, qp_y, qp_c, pkt_len = struct.unpack_from(">BBBI", body, cursor)
            cursor += 7
            packed = body[cursor : cursor + pkt_len]
            cursor += pkt_len
            q_planes = unpack_frame_planes_sparse(packed)
            rec_target = _decode_planes_to_ycrcb(q_planes, qp_y, qp_c, tune, deblock_strength, fcode == 0)
            if fcode == 0 or dec_ycrcb is None:
                dec_ycrcb = rec_target
            else:
                dec_ycrcb = np.clip(
                    dec_ycrcb.astype(np.int16) + rec_target.astype(np.int16) - 128, 0, 255
                ).astype(np.uint8)
            decoded_bgr.append(cv2.cvtColor(dec_ycrcb, cv2.COLOR_YCrCb2BGR))
    else:
        decoded_bgr = [cv2.cvtColor(y, cv2.COLOR_YCrCb2BGR) for y in rec_cache]
    decode_sec = time.perf_counter() - t_dec0

    t_met0 = time.perf_counter()
    decoded_mp4 = work_dir / "decoded_v058.mp4"
    expected_dur = (
        (effective_max_frames / max(fps, 1e-6))
        if effective_max_frames > 0
        else float(src_meta.get("duration_sec", 0.0))
    )
    _stitch_stream(
        decoded_bgr,
        valid_source,
        decoded_mp4,
        fps,
        w,
        h,
        expected_duration_sec=expected_dur,
        has_source_audio=bool(src_meta.get("has_audio", False)),
        strict_cap=(effective_max_frames > 0),
    )

    out_meta = _probe_media_info(decoded_mp4)
    src_dur = float(src_meta.get("duration_sec", 0.0))
    out_dur = float(out_meta.get("duration_sec", 0.0))
    audio_preserved = bool(out_meta.get("has_audio", False))
    if bool(src_meta.get("has_audio", False)) and not audio_preserved:
        raise RuntimeError("Audio track lost during muxing in _stitch_stream")
    if effective_max_frames == 0 and src_dur > 0.0 and abs(out_dur - src_dur) > max(0.75, 0.08 * src_dur):
        raise RuntimeError(f"Duration mismatch on full encode: source={src_dur:.2f}s vs output={out_dur:.2f}s")

    cap_src, cap_dec = cv2.VideoCapture(str(cfr_path)), cv2.VideoCapture(str(decoded_mp4))
    psnrs, ssims = [], []
    dec_count = 0
    while dec_count < frame_idx:
        ok1, fs = cap_src.read()
        ok2, fd = cap_dec.read()
        if not (ok1 and ok2):
            break
        if dec_count % max(1, metric_stride) == 0:
            p, s = fast_psnr_ssim(fs, fd)
            psnrs.append(p)
            ssims.append(s)
        dec_count += 1
    cap_src.release()
    cap_dec.release()
    metric_sec = time.perf_counter() - t_met0

    src_mb = valid_source.stat().st_size / (1024 * 1024)
    bxvc_mb = bxvc_path.stat().st_size / (1024 * 1024)
    report = {
        "version": "0.5.8-o1-dct16",
        "dct_block_size": DCT_SIZE,
        "source_mb": round(src_mb, 2),
        "bxvc_bitstream_mb": round(bxvc_mb, 2),
        "size_gate_passed": bxvc_mb <= src_mb,
        "frames_encoded": frame_idx,
        "frames_decoded_audited": dec_count,
        "i_frames": audit.i_frames,
        "p_frames": audit.p_frames,
        "source_duration_sec": round(src_dur, 2),
        "output_duration_sec": round(out_dur, 2),
        "audio_preserved": audio_preserved,
        "o1_resolver_slots": RESOLVER_SLOTS,
        "o1_resolver_active_keys": resolver.active_keys,
        "o1_zone_hits": resolver.hits,
        "o1_zones_skipped": total_zones_skipped,
        "post_decode_psnr_db": safe_float(float(np.mean(psnrs)) if psnrs else 0.0, precision=2),
        "post_decode_ssim": safe_float(float(np.mean(ssims)) if ssims else 0.0, precision=4),
        "encode_sec": round(encode_sec, 2),
        "decode_sec": round(decode_sec, 2),
        "metric_sec": round(metric_sec, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "analysis_runs": analysis_runs,
        "effective_gop_median": float(np.median(gop_history)) if gop_history else gop_size,
        "profile_counts": profile_counts,
        "verify_roundtrip": verify_roundtrip,
    }
    atomic_write(work_dir / "bxai_report.json", json.dumps(report, indent=2).encode("utf-8"))
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="BXAI-VC v0.5.8 16x16 DCT O(1) zone-resolved codec")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--scale-width", type=int, default=720)
    parser.add_argument("--base-qp", type=int, default=24)
    parser.add_argument("--chroma-offset", type=int, default=3)
    parser.add_argument("--deblock-strength", type=float, default=0.2)
    parser.add_argument("--tune", choices=["psnr", "ssim"], default="ssim")
    parser.add_argument("--entropy", choices=["bx", "zlib", "zstd"], default="zlib")
    parser.add_argument("--gop-size", type=int, default=12)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--metric-stride", type=int, default=4)
    parser.add_argument("--velocity-mode", choices=["compression", "balance", "quality"], default="balance")
    parser.add_argument("--analysis-stride", type=int, default=4)
    parser.add_argument("--zone-skip-mse", type=float, default=18.0)
    parser.add_argument("--no-o1-zones", action="store_true")
    parser.add_argument("--skip-roundtrip-verify", action="store_true")
    args = parser.parse_args()
    run_bxai_suite(
        source_mp4=args.source,
        work_dir=args.work_dir,
        fps=args.fps,
        scale_width=args.scale_width,
        base_qp=args.base_qp,
        chroma_offset=args.chroma_offset,
        deblock_strength=args.deblock_strength,
        tune=args.tune,
        entropy=args.entropy,
        gop_size=args.gop_size,
        max_frames=args.max_frames,
        metric_stride=args.metric_stride,
        velocity_mode=args.velocity_mode,
        analysis_stride=args.analysis_stride,
        enable_o1_zones=not args.no_o1_zones,
        zone_skip_mse=args.zone_skip_mse,
        verify_roundtrip=not args.skip_roundtrip_verify,
    )


if __name__ == "__main__":
    main()
