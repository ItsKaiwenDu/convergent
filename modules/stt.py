"""
Speech-to-Text (STT) Module for Convergent

High-performance, local-first audio/video transcription utility.
Uses whisper.cpp / whisper-cli with local GGML model caching and FFmpeg audio preprocessing.
Zero heavy runtime dependencies (no PyTorch required).
"""

import os
import stat
import sys
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple, Optional, List, Dict
from customs import npu as npu_config
from customs.run_command import (
    CURRENT_CHILD_THREADS,
    apply_ffmpeg_thread_limit,
    get_last_command_stderr,
    is_current_request_cancelled,
    run_command,
    which_cached,
)

# Local model cache directory
MODELS_DIR = Path.home() / ".cache" / "convergent" / "models"

# Standard GGML Whisper model download URLs
MODEL_URLS = {
    "tiny": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    "mini": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    "base": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    "standard": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    "small": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
    "medium": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
    "large-v3-turbo": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
    "turbo": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
    "large": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
}

# Approximate file sizes for display
MODEL_SIZES = {
    "tiny": "~75 MB",
    "mini": "~75 MB",
    "base": "~142 MB",
    "standard": "~142 MB",
    "small": "~466 MB",
    "medium": "~466 MB",
    "large-v3-turbo": "~1.5 GB",
    "turbo": "~1.5 GB",
    "large": "~1.5 GB",
}

# Pre-compiled CoreML encoder archives (Apple Neural Engine, opt-in via `make npu on`)
COREML_ENCODER_URLS = {
    "tiny": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-encoder.mlmodelc.zip",
    "mini": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-encoder.mlmodelc.zip",
    "base": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-encoder.mlmodelc.zip",
    "standard": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-encoder.mlmodelc.zip",
    "small": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-encoder.mlmodelc.zip",
    "medium": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-encoder.mlmodelc.zip",
    "large-v3-turbo": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-encoder.mlmodelc.zip",
    "turbo": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-encoder.mlmodelc.zip",
    "large": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-encoder.mlmodelc.zip",
}

COREML_ENCODER_SIZES = {
    "tiny": "~15 MB",
    "mini": "~15 MB",
    "base": "~38 MB",
    "standard": "~38 MB",
    "small": "~163 MB",
    "medium": "~163 MB",
    "large-v3-turbo": "~1.2 GB",
    "turbo": "~1.2 GB",
    "large": "~1.2 GB",
}

# User-friendly display names for STT models
MODEL_DISPLAY_NAMES = {
    "base": "base (~142MB, daily use)",
    "standard": "base (~142MB, daily use)",
    "tiny": "tiny (~75MB, fastest speed)",
    "mini": "tiny (~75MB, fastest speed)",
    "small": "small (~466MB, better accuracy)",
    "medium": "small (~466MB, better accuracy)",
    "turbo": "turbo (~1.5GB, best accuracy)",
    "large": "turbo (~1.5GB, best accuracy)",
    "large-v3-turbo": "turbo (~1.5GB, best accuracy)",
}


def required_dependencies(source_format, target_format, **options):
    return ["ffmpeg", "whisper"]


def _model_filename_stem(normalized_name: str) -> str:
    if normalized_name in ("turbo", "large-v3-turbo"):
        return "ggml-large-v3-turbo"
    return f"ggml-{normalized_name}"


def _download_url_to_file(url: str, temp_dest: Path, min_bytes: int = 1024 * 1024) -> None:
    download_success = False
    if which_cached("curl", shutil.which):
        cmd = ["curl", "-L", "-f", "--progress-bar", "-o", str(temp_dest), url]
        res = subprocess.run(cmd)
        if res.returncode == 0 and temp_dest.exists() and temp_dest.stat().st_size > min_bytes:
            download_success = True

    if not download_success:
        import ssl
        try:
            import certifi
            ssl_context = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            try:
                ssl_context = ssl._create_unverified_context()
            except Exception:
                ssl_context = None

        req = urllib.request.Request(url, headers={"User-Agent": "Convergent/1.0"})
        with urllib.request.urlopen(req, context=ssl_context) as response, open(temp_dest, "wb") as out_file:
            totalsize = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            blocksize = 1024 * 1024
            while True:
                chunk = response.read(blocksize)
                if not chunk:
                    break
                downloaded += len(chunk)
                out_file.write(chunk)
                if totalsize > 0:
                    percent = min(100.0, downloaded * 100.0 / totalsize)
                    sys.stderr.write(
                        f"\r[STT] Downloading: {percent:5.1f}% "
                        f"({downloaded / (1024 * 1024):.1f} MB / {totalsize / (1024 * 1024):.1f} MB)"
                    )
                    sys.stderr.flush()

    if not temp_dest.exists() or temp_dest.stat().st_size <= min_bytes:
        raise RuntimeError("Downloaded file is incomplete.")


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive while rejecting path traversal and symlink entries."""
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            mode = (info.external_attr >> 16)
            if stat.S_ISLNK(mode):
                raise RuntimeError(f"Refusing to extract symlink entry: {info.filename}")
            member_path = (dest_root / info.filename).resolve()
            if member_path != dest_root and dest_root not in member_path.parents:
                raise RuntimeError(f"Unsafe zip entry path detected: {info.filename}")
        for info in zf.infolist():
            zf.extract(info, dest_root)


def get_coreml_encoder_path(
    model_name: str = "base",
    model_path: Optional[Path] = None,
    auto_download: bool = False,
) -> Optional[Path]:
    """Locate (or optionally download) a CoreML encoder bundle beside the GGML model."""
    raw_name = (model_name or "base").lower().strip()
    normalized_name = normalize_model_name(raw_name)
    if normalized_name not in COREML_ENCODER_URLS:
        normalized_name = "base"

    if model_path is not None:
        base_dir = Path(model_path).parent
        stem = Path(model_path).stem
    else:
        base_dir = MODELS_DIR
        stem = _model_filename_stem(normalized_name)

    encoder_dir = base_dir / f"{stem}-encoder.mlmodelc"
    if encoder_dir.is_dir() and any(encoder_dir.iterdir()):
        return encoder_dir

    if not auto_download:
        return None

    url = COREML_ENCODER_URLS[normalized_name]
    base_dir.mkdir(parents=True, exist_ok=True)
    from rich.console import Console
    download_console = Console(stderr=True, highlight=False)
    download_console.print(
        f"\n[bold cyan]Downloading CoreML encoder for '{normalized_name}' "
        f"({COREML_ENCODER_SIZES.get(normalized_name, '')})...[/bold cyan]"
    )
    download_console.print(f"[dim]Saving to: {encoder_dir}[/dim]")

    tmp_zip = None
    tmp_extract = None
    try:
        fd_zip, tmp_zip_path = tempfile.mkstemp(suffix=".mlmodelc.zip", dir=str(base_dir))
        os.close(fd_zip)
        tmp_zip = Path(tmp_zip_path)
        _download_url_to_file(url, tmp_zip, min_bytes=1024 * 1024)

        tmp_extract = Path(tempfile.mkdtemp(prefix=".coreml_extract_", dir=str(base_dir)))
        _safe_extract_zip(tmp_zip, tmp_extract)

        candidates = [
            p for p in tmp_extract.rglob("*.mlmodelc") if p.is_dir() and any(p.iterdir())
        ]
        if not candidates:
            raise RuntimeError("Downloaded archive did not contain a valid .mlmodelc directory.")

        # Pick the top-most .mlmodelc bundle (shortest relative path)
        extracted_bundle = min(candidates, key=lambda p: len(p.parts))
        if encoder_dir.exists():
            shutil.rmtree(encoder_dir)
        os.replace(str(extracted_bundle), str(encoder_dir))
        download_console.print("\n[bold green]✓ CoreML encoder is ready.[/bold green]")
        return encoder_dir
    except Exception as e:
        raise RuntimeError(
            f"Failed to download CoreML encoder for '{normalized_name}' from {url}: {e}"
        ) from e
    finally:
        if tmp_zip is not None and tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        if tmp_extract is not None and tmp_extract.exists():
            shutil.rmtree(tmp_extract, ignore_errors=True)


def _prepare_coreml_encoder(model: str, interactive: bool, install: bool) -> None:
    if not npu_config.get_npu_enabled() or not npu_config.find_coreml_whisper_binary():
        return
    try:
        model_path = get_model_path(model, auto_download=False)
    except Exception:
        return
    if get_coreml_encoder_path(model, model_path=model_path, auto_download=False) is not None:
        return

    from customs.console import console, get_char
    normalized = normalize_model_name(model)
    size_label = COREML_ENCODER_SIZES.get(normalized, "unknown size")
    if not interactive and not install:
        return
    if interactive and not install:
        console.print(
            f"\n[bold yellow]CoreML ANE encoder for '{normalized}' ({size_label}) is not downloaded.[/bold yellow]"
        )
        console.print(
            " [bold cyan]Y.[/bold cyan] Download for ANE   [bold white]N.[/bold white] Use Metal GPU fallback"
        )
        choice = get_char("\nSelect Option: ").lower()
        console.print()
        if choice != "y":
            console.print("[dim]Skipping CoreML encoder; falling back to Metal GPU.[/dim]")
            return
    try:
        get_coreml_encoder_path(model, model_path=model_path, auto_download=True)
    except (OSError, RuntimeError) as exc:
        console.print(
            f"[yellow]Warning: {exc}. Falling back to Metal GPU.[/yellow]"
        )


def prepare_model(model, interactive=False, install=False):
    from customs.check_deps import MissingDependencyError
    from customs.console import console, get_char
    interactive = interactive and sys.stdin.isatty()
    try:
        get_model_path(model, auto_download=False)
        _prepare_coreml_encoder(model, interactive=interactive, install=install)
        return True
    except FileNotFoundError:
        pass
    normalized = normalize_model_name(model)
    message = f"Whisper model '{normalized}' ({MODEL_SIZES.get(normalized, 'unknown size')}) is not installed."
    if not interactive and not install:
        raise MissingDependencyError(message + " Rerun conversion with --install-deps to download it.")
    if interactive and not install:
        console.print(f"\n[bold yellow]{message}[/bold yellow]")
        console.print(" [bold cyan]Y.[/bold cyan] Download and continue   [bold white]N.[/bold white] Cancel")
        choice = get_char("\nSelect Option: ").lower()
        console.print()
        if choice != "y":
            console.print("[dim]Download cancelled.[/dim]")
            return False
    try:
        get_model_path(model, auto_download=True)
    except (OSError, RuntimeError) as exc:
        raise MissingDependencyError(str(exc)) from exc
    _prepare_coreml_encoder(model, interactive=interactive, install=install)
    return True


def normalize_model_name(model_name: str) -> str:
    """Normalizes friendly model names and aliases to canonical Whisper model identifiers."""
    name = (model_name or "base").lower().strip()
    aliases = {
        "standard": "base",
        "mini": "tiny",
        "medium": "small",
        "large": "turbo",
        "large-turbo": "turbo",
        "large-v3-turbo": "turbo",
        "large-v3": "turbo",
    }
    return aliases.get(name, name)


def find_whisper_binary() -> Optional[str]:
    """
    Finds whisper binary in PATH or common Homebrew / system installation locations.
    Returns binary path or None if not found.
    """
    candidates = [
        "whisper-cli",
        "whisper-cpp",
        "whisper.cpp",
        "whisper",
    ]
    for cand in candidates:
        found = which_cached(cand, shutil.which)
        if found:
            return found

    # Additional standard locations on macOS / Linux
    custom_paths = [
        "/opt/homebrew/bin/whisper-cli",
        "/opt/homebrew/bin/whisper-cpp",
        "/usr/local/bin/whisper-cli",
        "/usr/local/bin/whisper-cpp",
        Path.home() / ".local" / "bin" / "whisper-cli",
        Path.home() / ".local" / "bin" / "whisper-cpp",
    ]
    for p in custom_paths:
        p_obj = Path(p)
        if p_obj.exists() and os.access(p_obj, os.X_OK):
            return str(p_obj)

    return None


def get_model_path(model_name: str = "base", auto_download: bool = True) -> Path:
    """
    Resolves local path for a GGML Whisper model.
    If model does not exist locally and auto_download is True, downloads it to MODELS_DIR.
    """
    raw_name = (model_name or "base").lower().strip()
    normalized_name = normalize_model_name(raw_name)
    if normalized_name not in MODEL_URLS:
        normalized_name = "base"

    model_filename = f"{_model_filename_stem(normalized_name)}.bin"

    model_path = MODELS_DIR / model_filename
    if model_path.exists() and model_path.stat().st_size > 1024 * 1024:
        return model_path

    # Check common system whisper.cpp model locations
    alt_locations = [
        Path.home() / ".cache" / "whisper" / model_filename,
        Path("/opt/homebrew/share/whisper-cpp/models") / model_filename,
        Path("/usr/local/share/whisper.cpp/models") / model_filename,
    ]
    for alt in alt_locations:
        if alt.exists() and alt.stat().st_size > 1024 * 1024:
            return alt

    if not auto_download:
        raise FileNotFoundError(f"Whisper model '{normalized_name}' not found at {model_path}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    url = MODEL_URLS[normalized_name]
    display_title = MODEL_DISPLAY_NAMES.get(raw_name, MODEL_DISPLAY_NAMES.get(normalized_name, normalized_name))
    from rich.console import Console
    download_console = Console(stderr=True, highlight=False)
    download_console.print(f"\n[bold cyan]Downloading Whisper '{display_title}' ({MODEL_SIZES.get(normalized_name, '')})...[/bold cyan]")
    download_console.print(f"[dim]Saving to: {model_path}[/dim]")

    temp_dest = model_path.with_suffix(".tmp")
    try:
        _download_url_to_file(url, temp_dest, min_bytes=1024 * 1024)
        temp_dest.replace(model_path)
        download_console.print("\n[bold green]✓ Whisper model is ready.[/bold green]")
    except Exception as e:
        if temp_dest.exists():
            temp_dest.unlink()
        raise RuntimeError(f"Failed to download Whisper model '{normalized_name}' from {url}: {e}")

    return model_path


def extract_audio_for_stt(source: Path) -> Path:
    """
    Extracts and converts any audio or video container to a 16kHz, 16-bit mono WAV file
    for Whisper speech recognition using FFmpeg.
    Returns temporary Path (caller must remove).
    """
    if not which_cached("ffmpeg", shutil.which):
        raise RuntimeError("FFmpeg is required for audio extraction. Install via: brew install ffmpeg")

    fd, tmp_wav_path = tempfile.mkstemp(suffix="_convergent_stt_16k.wav")
    os.close(fd)
    temp_wav = Path(tmp_wav_path)
    cmd = apply_ffmpeg_thread_limit([
        "ffmpeg",
        "-i", str(source),
        "-vn",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        "-y",
        "-loglevel", "error",
        str(temp_wav)
    ])
    success, err = run_command(cmd)
    if not success or not temp_wav.exists():
        if temp_wav.exists():
            temp_wav.unlink()
        raise RuntimeError(f"FFmpeg audio extraction failed: {err or 'Unknown error'}")

    return temp_wav


def convert_audio_to_text(
    source_path: Path,
    target_ext: str = "TXT",
    model: str = "base",
    language: Optional[str] = None,
    **kwargs
) -> Tuple[bool, str]:
    """
    Transcribes audio or video file to TXT, SRT, VTT, or MD format.

    Args:
        source_path: Path to audio or video file.
        target_ext: Target extension ('TXT', 'SRT', 'VTT', 'MD').
        model: Whisper model size ('standard' / 'base', 'mini' / 'tiny', 'medium' / 'small', 'large' / 'turbo').
        language: Language code (e.g. 'en', 'auto').

    Returns:
        (success: bool, error_message: str)
    """
    source = Path(source_path)
    target_ext = target_ext.upper().lstrip(".")
    output = source.with_suffix(f".{target_ext.lower()}")

    if target_ext not in ("TXT", "SRT", "VTT", "MD"):
        return False, f"Unsupported STT target format: {target_ext}. Choose from TXT, SRT, VTT, MD."

    metal_binary = find_whisper_binary()
    coreml_binary = (
        npu_config.find_coreml_whisper_binary()
        if npu_config.get_npu_enabled()
        else None
    )
    if not metal_binary and not coreml_binary:
        return False, (
            "No Speech-to-Text engine found. "
            "Please install whisper.cpp via: brew install whisper-cpp"
        )

    temp_wav = None
    temp_out_dir = None
    temp_out_prefix = None
    try:
        temp_wav = extract_audio_for_stt(source)
        temp_out_dir = Path(tempfile.mkdtemp(prefix="convergent_stt_out_"))
        temp_out_prefix = temp_out_dir / "transcript"

        try:
            model_path = get_model_path(model_name=model, auto_download=False)
        except Exception as e:
            return False, f"Could not load Whisper model: {e}"

        use_coreml = False
        if coreml_binary:
            encoder_path = get_coreml_encoder_path(
                model_name=model, model_path=model_path, auto_download=False
            )
            use_coreml = (
                encoder_path is not None and encoder_path.parent == model_path.parent
            )

        active_binary = coreml_binary if use_coreml else (metal_binary or coreml_binary)

        # Determine output flags based on target_ext
        base_args = [
            "-m", str(model_path),
            "-f", str(temp_wav),
            "-of", str(temp_out_prefix),
        ]

        if target_ext == "TXT":
            base_args.append("-nt")  # No timestamps in plain text output
            base_args.append("-otxt")
        elif target_ext == "SRT":
            base_args.append("-osrt")
        elif target_ext == "VTT":
            base_args.append("-ovtt")
        elif target_ext == "MD":
            base_args.append("-otxt")
            base_args.append("-osrt")

        if language and language.lower() not in ("auto", "none"):
            base_args.extend(["-l", language.lower()])

        child_threads = CURRENT_CHILD_THREADS.get()
        if child_threads is not None and "-t" not in base_args and "--threads" not in base_args:
            base_args.extend(["-t", str(child_threads)])

        def _clear_partial_outputs():
            for partial in temp_out_dir.glob("*"):
                try:
                    partial.unlink()
                except OSError:
                    pass

        success, err_msg = run_command([active_binary] + base_args)
        # If CoreML (ANE) run fails, fall back cleanly to standard Metal GPU whisper-cli.
        if (
            not success
            and not is_current_request_cancelled()
            and use_coreml
            and metal_binary
            and metal_binary != coreml_binary
        ):
            _clear_partial_outputs()
            active_binary = metal_binary
            success, err_msg = run_command([active_binary] + base_args)

        if (
            not success
            and not is_current_request_cancelled()
            and "-ng" not in base_args
            and "--no-gpu" not in base_args
        ):
            lowered_err = (err_msg or "").lower()
            if any(
                tok in lowered_err
                for tok in (
                    "coreml", "ane", "mlmodel", "metal", "ggml_metal",
                    "signal 11", "signal 6", "gpu", "cuda", "vulkan", "opencl",
                )
            ):
                _clear_partial_outputs()
                success, err_msg = run_command([active_binary] + base_args + ["-ng"])
        if not success:
            return False, f"Whisper transcription failed: {err_msg}"

        if is_current_request_cancelled():
            return False, "Operation cancelled."

        generated_txt = Path(f"{temp_out_prefix}.txt")
        generated_srt = Path(f"{temp_out_prefix}.srt")
        generated_vtt = Path(f"{temp_out_prefix}.vtt")

        backend_err = (err_msg.strip() if err_msg else "") or get_last_command_stderr().strip()
        err_detail = f": {backend_err}" if backend_err else ""
        if target_ext == "TXT":
            if generated_txt.exists():
                shutil.move(str(generated_txt), str(output))
                return True, ""
            return False, f"Whisper failed to produce TXT output{err_detail}"

        elif target_ext == "SRT":
            if generated_srt.exists():
                shutil.move(str(generated_srt), str(output))
                return True, ""
            return False, f"Whisper failed to produce SRT output{err_detail}"

        elif target_ext == "VTT":
            if generated_vtt.exists():
                shutil.move(str(generated_vtt), str(output))
                return True, ""
            return False, f"Whisper failed to produce VTT output{err_detail}"

        elif target_ext == "MD":
            if not generated_txt.exists():
                return False, f"Whisper failed to produce MD output{err_detail}"

            # Compose a formatted Markdown transcript with title & content
            content = ""
            with open(generated_txt, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().strip()
            
            srt_content = ""
            if generated_srt.exists():
                with open(generated_srt, "r", encoding="utf-8", errors="ignore") as f:
                    srt_content = f.read().strip()

            md_text = f"# Transcript: {source.name}\n\n"
            md_text += f"> **Source**: `{source.name}`  \n"
            md_text += f"> **Model**: Whisper `{model}`  \n\n"
            md_text += "## Text\n\n"
            md_text += content if content else "_No speech detected._\n"
            
            if srt_content:
                md_text += "\n\n<details>\n<summary><b>Subtitles with Timestamps (SRT)</b></summary>\n\n```srt\n"
                md_text += srt_content
                md_text += "\n```\n</details>\n"

            with open(output, "w", encoding="utf-8") as f:
                f.write(md_text)
            return True, ""

        return False, f"Unknown target format: {target_ext}"

    except Exception as e:
        return False, str(e)
    finally:
        if temp_wav and temp_wav.exists():
            try:
                temp_wav.unlink()
            except Exception:
                pass
        if temp_out_dir and temp_out_dir.exists():
            shutil.rmtree(temp_out_dir, ignore_errors=True)
