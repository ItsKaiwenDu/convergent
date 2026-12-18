import json
import multiprocessing
import os
import threading
import time
import subprocess
from pathlib import Path
from customs.run_command import run_command

CACHE_FILE = Path.home() / ".convergent_hwcache.json"
CACHE_TTL = 7 * 86400  # 7 days in seconds

_cached_capabilities = None
_CAPABILITIES_LOCK = threading.Lock()


def detect_capabilities(force_refresh=False):
    """
    Probes FFmpeg for hardware acceleration capabilities and caches result.
    """
    global _cached_capabilities

    if not force_refresh and _cached_capabilities is not None:
        return _cached_capabilities

    with _CAPABILITIES_LOCK:
        if not force_refresh and _cached_capabilities is not None:
            return _cached_capabilities

        if not force_refresh and CACHE_FILE.exists():
            try:
                mtime = CACHE_FILE.stat().st_mtime
                if time.time() - mtime < CACHE_TTL:
                    with open(CACHE_FILE, "r", encoding="utf-8") as f:
                        _cached_capabilities = json.load(f)
                        return _cached_capabilities
            except Exception:
                pass

        capabilities = {
            "videotoolbox": False,
            "nvenc": False,
            "qsv": False,
            "vaapi": False,
        }

        try:
            res = subprocess.run(
                ["ffmpeg", "-encoders"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            encoders_output = res.stdout if res.returncode == 0 else ""

            if "h264_videotoolbox" in encoders_output:
                capabilities["videotoolbox"] = True
            if "h264_nvenc" in encoders_output:
                capabilities["nvenc"] = True
            if "h264_qsv" in encoders_output:
                capabilities["qsv"] = True
            if "h264_vaapi" in encoders_output and Path("/dev/dri/renderD128").exists():
                capabilities["vaapi"] = True

        except Exception:
            pass

        try:
            tmp_cache = CACHE_FILE.parent / f".{CACHE_FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp_cache, "w", encoding="utf-8") as f:
                json.dump(capabilities, f)
            os.replace(str(tmp_cache), str(CACHE_FILE))
        except Exception:
            pass

        _cached_capabilities = capabilities
        return capabilities


def get_video_encoder(target_ext, mode="auto"):
    """
    Returns a tuple of (encoder_name, extra_flags, mode_tag) for target format
    based on system hardware acceleration capabilities and user mode choice.

    - target_ext: e.g. "MP4", "MOV", "MKV", "AVI", "WEBM"
    - mode: "auto", "videotoolbox", "nvenc", "qsv", "vaapi", "none"
    """
    ext = target_ext.upper()
    mode = (mode or "auto").lower()

    if ext not in ("MP4", "MOV", "MKV", "AVI"):
        if ext == "WEBM":
            return ("libvpx-vp9", ["-b:v", "0", "-crf", "30", "-row-mt", "1", "-cpu-used", "4"], "🐢 libvpx-vp9")
        return (None, [], "")

    if mode == "none":
        return ("libx264", ["-pix_fmt", "yuv420p"], "🐢 libx264")

    caps = detect_capabilities()

    use_vt = (mode == "videotoolbox") or (mode == "auto" and caps.get("videotoolbox"))
    use_nvenc = (mode == "nvenc") or (mode == "auto" and not use_vt and caps.get("nvenc"))
    use_qsv = (mode == "qsv") or (mode == "auto" and not use_vt and not use_nvenc and caps.get("qsv"))
    use_vaapi = (mode == "vaapi") or (mode == "auto" and not use_vt and not use_nvenc and not use_qsv and caps.get("vaapi"))

    if use_vt:
        return (
            "h264_videotoolbox",
            ["-allow_sw", "0", "-q:v", "65", "-pix_fmt", "yuv420p"],
            "⚡ videotoolbox",
        )
    elif use_nvenc:
        return ("h264_nvenc", ["-pix_fmt", "yuv420p"], "⚡ nvenc")
    elif use_qsv:
        return ("h264_qsv", ["-pix_fmt", "yuv420p"], "⚡ qsv")
    elif use_vaapi:
        return ("h264_vaapi", [], "⚡ vaapi")

    return ("libx264", ["-pix_fmt", "yuv420p"], "🐢 libx264")


def get_hwaccel_cmd_parts(encoder, extra_flags):
    """
    Splits hardware-encoder flags into (pre_input_flags, extra_vf_filters, post_flags)
    so pre-input options like -hwaccel / -vaapi_device precede -i and filters merge cleanly.

    Note: h264_videotoolbox intentionally omits `-hwaccel videotoolbox` because pairing
    VideoToolbox hardware decode with VideoToolbox hardware encode in FFmpeg can deadlock
    indefinitely on macOS (0% CPU/GPU) for certain MOV/HEVC/VFR inputs.
    """
    if encoder == "h264_nvenc":
        return (["-hwaccel", "cuda"], [], list(extra_flags or []))
    if encoder == "h264_qsv":
        return (["-hwaccel", "qsv"], [], list(extra_flags or []))
    if encoder == "h264_vaapi":
        return (["-vaapi_device", "/dev/dri/renderD128"], ["format=nv12", "hwupload"], list(extra_flags or []))
    return ([], [], list(extra_flags or []))


def get_optimal_workers(total_files, *, is_gpu_heavy=False, is_stt=False, requested_jobs=None):
    """
    Computes an optimal worker count for batch processing.
    Caps concurrency for GPU-bound workloads (hardware video encoding and Whisper STT)
    to avoid saturating media engines or VRAM and triggering silent software fallbacks.
    """
    if total_files <= 0:
        return 1
    cpu_count = multiprocessing.cpu_count() or 4
    if requested_jobs is not None and requested_jobs > 0:
        return min(requested_jobs, total_files)
    if is_stt:
        return min(2, cpu_count, total_files)
    if is_gpu_heavy:
        return min(4, cpu_count, total_files)
    return min(cpu_count, total_files)
