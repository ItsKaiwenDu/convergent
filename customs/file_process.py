import os
import sys
import json
import time
import uuid
import tempfile
import datetime
import shlex
import shutil
import concurrent.futures
import multiprocessing
import contextvars
import threading
from pathlib import Path
from dataclasses import dataclass
from typing import List
from customs.run_command import (
    CURRENT_CHILD_THREADS,
    compute_child_thread_limit,
    is_current_request_cancelled,
    send_many_to_trash,
    send_to_trash,
)
from customs.check_deps import MissingDependencyError
from customs.hwaccel import get_optimal_workers

_ORIG_SEND_TO_TRASH = send_to_trash
_TMP_DIR_CACHE = {}
_TMP_DIR_LOCK = threading.Lock()

FAILED_RUN_FILE = Path.home() / ".convergent_failed.json"


def _is_same_path(p1: Path, p2: Path) -> bool:
    """Return True if p1 and p2 refer to the same file on disk or identical resolved path."""
    try:
        if (p1.exists() or p1.is_symlink()) and (p2.exists() or p2.is_symlink()):
            return os.path.samefile(p1, p2)
    except OSError:
        pass
    try:
        r1, r2 = p1.resolve(), p2.resolve()
        if sys.platform == "darwin" or os.name == "nt":
            return str(r1).lower() == str(r2).lower()
        return r1 == r2
    except OSError:
        return str(p1) == str(p2)

def save_failed_run(failed_files, source_formats, target_format, fps=None, bitrate=None, md_pdf_mode=None, strip_metadata=False, use_cache=True, *, ocr=False, stt=False, model="base", language=None, hwaccel="auto", dpi=None):
    if not failed_files:
        clear_failed_run()
        return
    
    data = {
        "paths": [str(f.resolve()) for f in failed_files],
        "source_formats": source_formats,
        "target_format": target_format,
        "fps": fps,
        "bitrate": bitrate,
        "md_pdf_mode": md_pdf_mode,
        "strip_metadata": strip_metadata,
        "use_cache": use_cache,
        "ocr": ocr, "stt": stt, "model": model, "language": language,
        "hwaccel": hwaccel, "dpi": dpi,
    }
    try:
        with open(FAILED_RUN_FILE, 'w') as f:
            json.dump(data, f, indent=4)
    except Exception:
        pass

def retry_options(saved_run):
    defaults = dict(fps=None, bitrate=None, md_pdf_mode=None, strip_metadata=False,
                    use_cache=True, ocr=False, stt=False, model="base", language=None,
                    hwaccel="auto", dpi=None)
    return {key: saved_run.get(key, default) for key, default in defaults.items()}


def load_failed_run():
    if FAILED_RUN_FILE.exists():
        try:
            with open(FAILED_RUN_FILE, 'r') as f:
                data = json.load(f)
                if isinstance(data, dict) and "paths" in data:
                    return data
        except Exception:
            pass
    return None

def clear_failed_run():
    if FAILED_RUN_FILE.exists():
        try:
            FAILED_RUN_FILE.unlink()
        except Exception:
            pass


try:
    from rich.table import Table
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn, TimeRemainingColumn
    from rich.markup import escape
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    escape = lambda x: x

@dataclass
class FormatDef:
    name: str
    category_id: str
    targets: List[str]
    handler_method: str

FORMAT_REGISTRY = [
    # Image Category ("2")
    FormatDef("ARW", "2", ["JPG", "PNG", "WEBP", "PDF", "TIF", "BMP", "HEIC", "HEIF", "AVIF"], "convert_image"),
    FormatDef("AVIF", "2", ["JPG", "PNG", "WEBP", "PDF", "TIF", "BMP", "HEIC", "HEIF"], "convert_image"),
    FormatDef("BMP", "2", ["JPG", "PNG", "WEBP", "PDF", "TIF", "HEIC", "HEIF", "AVIF"], "convert_image"),
    FormatDef("DNG", "2", ["JPG", "PNG", "WEBP", "PDF", "TIF", "BMP", "HEIC", "HEIF", "AVIF"], "convert_image"),
    FormatDef("HEIC", "2", ["JPG", "PNG", "WEBP", "PDF", "TIF", "BMP", "HEIF", "AVIF", "TXT", "MD", "DOCX"], "convert_image"),
    FormatDef("HEIF", "2", ["JPG", "PNG", "WEBP", "PDF", "TIF", "BMP", "HEIC", "AVIF"], "convert_image"),
    FormatDef("JPG", "2", ["PNG", "WEBP", "PDF", "TIF", "BMP", "HEIC", "HEIF", "AVIF", "TXT", "MD", "DOCX"], "convert_image"),
    FormatDef("PNG", "2", ["JPG", "WEBP", "PDF", "TIF", "BMP", "HEIC", "HEIF", "AVIF", "TXT", "MD", "DOCX"], "convert_image"),
    FormatDef("SVG", "2", ["JPG", "PNG", "WEBP", "PDF", "TIF", "BMP", "HEIC", "HEIF", "AVIF"], "convert_image"),
    FormatDef("TIF", "2", ["JPG", "PNG", "WEBP", "PDF", "BMP", "HEIC", "HEIF", "AVIF", "TXT", "MD", "DOCX"], "convert_image"),
    FormatDef("WEBP", "2", ["JPG", "PNG", "PDF", "TIF", "BMP", "HEIC", "HEIF", "AVIF", "TXT", "MD", "DOCX"], "convert_image"),

    # Video Category ("3")
    FormatDef("AVI", "3", ["MOV", "MP4", "WEBM", "GIF", "MKV", "MP3", "WAV", "AAC", "M4A", "FLAC", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_video"),
    FormatDef("GIF", "3", ["MOV", "MP4", "WEBM", "AVI", "MKV"], "convert_video"),
    FormatDef("MKV", "3", ["MOV", "MP4", "WEBM", "GIF", "AVI", "MP3", "WAV", "AAC", "M4A", "FLAC", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_video"),
    FormatDef("MOV", "3", ["MP4", "WEBM", "GIF", "AVI", "MKV", "MP3", "WAV", "AAC", "M4A", "FLAC", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_video"),
    FormatDef("MP4", "3", ["MOV", "WEBM", "GIF", "MKV", "MP3", "WAV", "AAC", "M4A", "FLAC", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_video"),
    FormatDef("WEBM", "3", ["MOV", "MP4", "GIF", "AVI", "MKV", "MP3", "WAV", "AAC", "M4A", "FLAC", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_video"),

    # Audio Category ("4")
    FormatDef("AAC", "4", ["MP3", "WAV", "M4A", "FLAC", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_audio"),
    FormatDef("FLAC", "4", ["MP3", "WAV", "M4A", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_audio"),
    FormatDef("M4A", "4", ["MP3", "WAV", "FLAC", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_audio"),
    FormatDef("MP3", "4", ["WAV", "M4A", "FLAC", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_audio"),
    FormatDef("OGG", "4", ["MP3", "WAV", "M4A", "FLAC", "TXT", "SRT", "VTT", "MD"], "convert_audio"),
    FormatDef("WAV", "4", ["MP3", "M4A", "FLAC", "OGG", "TXT", "SRT", "VTT", "MD"], "convert_audio"),

    # Document Category ("5")
    FormatDef("DOCX", "5", ["PDF", "HTML"], "convert_office"),
    FormatDef("HTML", "5", ["PDF", "MD", "TXT", "DOCX", "RTF"], "convert_html"),
    FormatDef("MD", "5", ["PDF", "HTML", "TXT"], "convert_markdown"),
    FormatDef("PDF", "5", ["JPG", "PNG", "TIF", "BMP", "TXT", "MD", "DOCX"], "convert_pdf"),
    FormatDef("PPTX", "5", ["PDF", "HTML"], "convert_office"),
    FormatDef("RTF", "5", ["PDF", "HTML"], "convert_office"),
    FormatDef("TXT", "5", ["PDF", "HTML", "DOCX", "MD", "RTF"], "convert_txt"),
]

def is_ignored_system_file(path: Path) -> bool:
    """Return True for macOS AppleDouble (._*), .DS_Store, and __MACOSX metadata artifacts."""
    name = path.name
    return name.startswith("._") or name == ".DS_Store" or "__MACOSX" in path.parts


def normalize_format_alias(fmt: str) -> str:
    """
    Normalizes format extension aliases (e.g. JPEG -> JPG, TIFF -> TIF, HTM -> HTML).
    """
    if not fmt:
        return ""
    fmt_upper = str(fmt).upper().lstrip(".")
    aliases = {
        "JPEG": "JPG",
        "TIFF": "TIF",
        "HTM": "HTML",
    }
    return aliases.get(fmt_upper, fmt_upper)


def get_convergent_tmp_dir() -> Path:
    """
    Returns ~/.convergent/tmp directory, ensuring it exists and is writable.
    Falls back to system temp directory if ~/.convergent cannot be created or written to (e.g. permission denied).
    Replaces repo-root .convergent_tmp to avoid modifying repo and avoid permission errors in read-only installs.
    Caches the probed directory per Path.home() so repeated calls avoid filesystem probe churn.
    """
    home_key = str(Path.home())
    with _TMP_DIR_LOCK:
        cached = _TMP_DIR_CACHE.get(home_key)
    if cached is not None and cached.is_dir():
        return cached

    try:
        tmp_dir = Path.home() / ".convergent" / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        probe = tmp_dir / f".probe_{uuid.uuid4().hex[:8]}"
        probe.touch()
        probe.unlink()
    except (PermissionError, OSError):
        tmp_dir = Path(tempfile.gettempdir()) / "convergent_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)

    with _TMP_DIR_LOCK:
        _TMP_DIR_CACHE[home_key] = tmp_dir
    return tmp_dir


def get_expected_output_path(source_file: Path, target_format: str, output_dir: Path = None) -> Path:
    """
    Returns expected output Path (file or directory) for a given source file and target format.
    PDF to images (JPG/PNG/etc.) creates a directory named '{stem}_images', whereas PDF to text (OCR)
    or standard conversions create a file named '{stem}.{target_format.lower()}'.
    """
    target_upper = normalize_format_alias(target_format)
    parent = Path(os.path.expanduser(str(output_dir))).resolve() if output_dir else source_file.parent
    if source_file.suffix.lower() == ".pdf" and target_upper in ("JPG", "PNG", "TIF", "BMP"):
        return parent / f"{source_file.stem}_images"
    return parent / f"{source_file.stem}.{target_upper.lower()}"


def process_single_file(conv, f, target_format, fps=None, bitrate=None, md_pdf_mode=None, strip_metadata=False, ocr=False, stt=False, model="base", language=None, hwaccel="auto", dpi=None, output_dir=None, explicit_output_file=None, overwrite=True):
    """
    Processes a single file conversion using provided Converter instance.
    """
    start_time = time.perf_counter()
    source_fmt = normalize_format_alias(f.suffix.lower()[1:])
    target_format = normalize_format_alias(target_format)
    
    if explicit_output_file:
        output_file = Path(os.path.expanduser(str(explicit_output_file))).resolve()
        is_distinct_dest = True
    else:
        output_file = get_expected_output_path(f, target_format, output_dir=output_dir)
        out_dir_resolved = Path(os.path.expanduser(str(output_dir))).resolve() if output_dir else None
        is_distinct_dest = (out_dir_resolved is not None and out_dir_resolved != f.parent.resolve())

    if target_format not in conv.formats.get(source_fmt, []):
        duration = time.perf_counter() - start_time
        if source_fmt == target_format:
            if strip_metadata and source_fmt in ("JPG", "PNG", "WEBP", "TIF", "BMP", "HEIC", "HEIF", "AVIF"):
                pass
            elif ocr and source_fmt == "PDF":
                pass
            elif is_distinct_dest:
                if (output_file.exists() or output_file.is_symlink()) and not overwrite and not _is_same_path(output_file, f):
                    return f.name, False, f"Destination already exists: {output_file.name}. Choose another output path or set overwrite=True.", duration
                try:
                    output_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, output_file)
                    return f.name, True, "", duration
                except Exception as e:
                    return f.name, False, f"Failed to copy file to destination: {e}", duration
            else:
                return f.name, True, "Skipped (Same format)", duration
        else:
            return f.name, False, f"Target {target_format} not supported for {source_fmt}", duration

    success = False
    error = ""
    extra_kwargs = {}
    if output_dir and not explicit_output_file:
        extra_kwargs["output_dir"] = output_dir
    if source_fmt in ("MD", "HTML", "TXT"):
        extra_kwargs["resource_dir"] = f.parent

    fmt_def = next((fd for fd in FORMAT_REGISTRY if fd.name == source_fmt), None)
    if fmt_def:
        handler = getattr(conv, fmt_def.handler_method, None)
        if handler:
            is_pdf_to_images = (source_fmt == "PDF" and target_format in ("JPG", "PNG", "TIF", "BMP"))
            
            if is_distinct_dest and (not is_pdf_to_images or explicit_output_file is not None):
                stage_parent = str(output_file.parent) if output_file.parent.is_dir() else None
                try:
                    stage_ctx = tempfile.TemporaryDirectory(prefix=".convergent_stage_", dir=stage_parent)
                except OSError:
                    stage_ctx = tempfile.TemporaryDirectory(prefix="convergent_stage_")
                with stage_ctx as staging_dir_str:
                    staging_path = Path(staging_dir_str)
                    staged_input = staging_path / f.name
                    try:
                        if source_fmt != target_format:
                            try:
                                os.symlink(str(f.resolve()), str(staged_input))
                            except OSError:
                                shutil.copy2(str(f), str(staged_input))
                        else:
                            shutil.copy2(str(f), str(staged_input))
                    except Exception as e:
                        return f.name, False, f"Failed to stage input file: {e}", time.perf_counter() - start_time
                    
                    staged_out = get_expected_output_path(staged_input, target_format)
                    staged_extra_kwargs = dict(extra_kwargs)
                    if ocr and source_fmt == "PDF" and target_format == "PDF":
                        staged_extra_kwargs["allow_overwrite_source"] = True
                    success, error = handler(
                        staged_input,
                        target_format,
                        fps=fps,
                        bitrate=bitrate,
                        md_pdf_mode=md_pdf_mode,
                        strip_metadata=strip_metadata,
                        ocr=ocr,
                        stt=stt,
                        model=model,
                        language=language,
                        hwaccel=hwaccel,
                        dpi=dpi,
                        **staged_extra_kwargs
                    )
                    if is_current_request_cancelled():
                        return f.name, False, "Operation cancelled.", time.perf_counter() - start_time
                    if success:
                        if (output_file.exists() or output_file.is_symlink()) and not _is_same_path(output_file, f):
                            if not overwrite:
                                return f.name, False, f"Destination already exists: {output_file.name}. Choose another output path or set overwrite=True.", time.perf_counter() - start_time
                            send_to_trash(output_file)
                            if output_file.is_dir() and not output_file.is_symlink():
                                shutil.rmtree(output_file)
                            elif output_file.exists() or output_file.is_symlink():
                                output_file.unlink()

                        if staged_out.exists():
                            output_file.parent.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(staged_out), str(output_file))
                        elif staged_input.resolve() == staged_out.resolve():
                            output_file.parent.mkdir(parents=True, exist_ok=True)
                            if staged_input.is_symlink():
                                shutil.copy2(str(staged_input), str(output_file))
                            else:
                                shutil.move(str(staged_input), str(output_file))
                        else:
                            success = False
                            error = f"Expected staged output was not found: {staged_out.name}"
            else:
                success, error = handler(
                    f,
                    target_format,
                    fps=fps,
                    bitrate=bitrate,
                    md_pdf_mode=md_pdf_mode,
                    strip_metadata=strip_metadata,
                    ocr=ocr,
                    stt=stt,
                    model=model,
                    language=language,
                    hwaccel=hwaccel,
                    dpi=dpi,
                    **extra_kwargs
                )
                if is_current_request_cancelled():
                    return f.name, False, "Operation cancelled.", time.perf_counter() - start_time
        else:
            error = f"Handler method {fmt_def.handler_method} not found on Converter"
    else:
        error = f"Source format {source_fmt} not supported"
    
    if is_current_request_cancelled():
        return f.name, False, "Operation cancelled.", time.perf_counter() - start_time
    
    duration = time.perf_counter() - start_time
    return f.name, success, error, duration

def process(conv, console, get_char, source_formats, target_format, paths, fps=None, bitrate=None, jobs=None, overwrite=False, skip=False, md_pdf_mode=None, strip_metadata=False, interactive=True, ocr=False, stt=False, model="base", language=None, success_map=None, use_cache=True, hwaccel="auto", dpi=None, output_dir=None, failed_details=None, cached_out_list=None, skipped_out_list=None, skip_same_format=False):
    """
    Processes a batch of files for conversion.
    """
    if isinstance(paths, str):
        paths = [paths]
        
    out_dir_path = Path(os.path.expanduser(output_dir)).resolve() if output_dir else None
    if out_dir_path:
        out_dir_path.mkdir(parents=True, exist_ok=True)

    files = []
    source_fmts_upper = [normalize_format_alias(fmt) for fmt in source_formats]
    target_format = normalize_format_alias(target_format)
    found_extensions = set()
    has_dir_path = False
    
    for p in paths:
        path_obj = Path(os.path.expanduser(p))
        if path_obj.is_file():
            if is_ignored_system_file(path_obj):
                continue
            ext = normalize_format_alias(path_obj.suffix.lower()[1:])
            if ext in source_fmts_upper:
                files.append(path_obj)
            else:
                if path_obj.suffix:
                    found_extensions.add(path_obj.suffix.lower())
        elif path_obj.is_dir():
            has_dir_path = True
            for item in sorted(path_obj.iterdir(), key=lambda entry: entry.name):
                if item.is_file() and not is_ignored_system_file(item):
                    ext = normalize_format_alias(item.suffix.lower()[1:])
                    if ext in source_fmts_upper:
                        files.append(item)
                    if item.suffix:
                        found_extensions.add(item.suffix.lower())
    
    if not files:
        if len(source_formats) == 1:
            msg = f"No {source_formats[0]} files found in provided paths."
        else:
            msg = "No matching files found in provided paths."
        
        if found_extensions:
            sorted_exts = sorted(list(found_extensions))
            msg += f" Found: {', '.join(sorted_exts)}"
            
        console.print(f"[bold red]{msg}[/bold red]")
        if failed_details is not None:
            failed_details.append({"file": "", "name": "", "error": msg})
        return []

    same_format_skipped_count = 0
    image_strip_formats = ("JPG", "PNG", "WEBP", "TIF", "BMP", "HEIC", "HEIF", "AVIF")
    remaining_files = []
    for f in files:
        src_fmt = normalize_format_alias(f.suffix.lower()[1:])
        needs_same_fmt_work = (
            (strip_metadata and src_fmt in image_strip_formats)
            or (ocr and src_fmt == "PDF")
        )
        is_distinct = (out_dir_path is not None and out_dir_path != f.parent.resolve())
        if src_fmt == target_format and not needs_same_fmt_work and (skip_same_format or (has_dir_path and not is_distinct)):
            same_format_skipped_count += 1
            if skipped_out_list is not None:
                skipped_out_list.append(str(f.resolve()))
            continue
        remaining_files.append(f)

    if same_format_skipped_count > 0:
        console.print(f"[dim]Skipped {same_format_skipped_count} file(s) already in {target_format} format.[/dim]")

    files = remaining_files
    if not files:
        console.print(f"[bold green]All {same_format_skipped_count} file(s) already in {target_format} format and were skipped.[/bold green]")
        return []

    # Pre-compute stem disambiguation target_map before cache pre-filtering and conflict detection
    dest_counts = {}
    natural_targets = {}
    for f in files:
        target = get_expected_output_path(f, target_format, output_dir=out_dir_path)
        natural_targets[f] = target
        dest_counts[target] = dest_counts.get(target, 0) + 1

    colliding_targets = {t for t, count in dest_counts.items() if count > 1}
    target_map = {}
    claimed_targets = set()

    for f in files:
        nat = natural_targets[f]
        if nat not in colliding_targets:
            target_map[f] = nat
            claimed_targets.add(nat)

    for f in files:
        if f in target_map:
            continue
        nat = natural_targets[f]
        src_ext = f.suffix.lstrip(".").lower()
        candidate = nat.parent / f"{f.stem}_{src_ext}{nat.suffix}"
        counter = 1
        while candidate in claimed_targets:
            candidate = nat.parent / f"{f.stem}_{src_ext}_{counter}{nat.suffix}"
            counter += 1
        target_map[f] = candidate
        claimed_targets.add(candidate)

    # Content-Addressable Cache pre-filter (automatic by default, bypass via --no-cache)
    cached_count = 0
    cached_skipped_files = []  # list of (src, out, reason)
    cache_mgr = None
    if use_cache:
        try:
            from customs.cache import CacheManager
            cache_mgr = CacheManager()
            params_for_cache = {
                "target": target_format,
                "fps": fps,
                "bitrate": bitrate,
                "md_pdf_mode": md_pdf_mode,
                "strip_metadata": strip_metadata,
                "ocr": ocr,
                "stt": stt,
                "model": model,
                "language": language,
                "dpi": dpi,
            }
            remaining_after_cache = []
            check_pairs = [
                (f, target_map.get(f, get_expected_output_path(f, target_format, output_dir=out_dir_path)))
                for f in files
            ]
            batch_results = cache_mgr.check_batch(check_pairs, params_for_cache)
            for f, out_path, is_valid, reason in batch_results:
                if is_valid:
                    cached_count += 1
                    cached_skipped_files.append((f, out_path, reason))
                    if cached_out_list is not None:
                        cached_out_list.append(str(out_path.resolve()))
                    # Keep success_map in sync for move/undo flows – treat cached outputs as "converted" for post-actions
                    if isinstance(success_map, dict):
                        if not _is_same_path(out_path, f):
                            success_map[out_path] = f
                    try:
                        console.print(f" [dim]↷ {f.name} → cached ({reason})[/dim]")
                    except Exception:
                        pass
                else:
                    remaining_after_cache.append(f)
            if cached_count > 0:
                console.print(f"[bold cyan]⚡ Cache: {cached_count} file(s) already up-to-date, skipping...[/bold cyan]")
            files = remaining_after_cache
            if not files:
                if cache_mgr:
                    try:
                        cache_mgr.close()
                    except Exception:
                        pass
                if cached_skipped_files:
                    console.print(f"[bold green]✓ All {cached_count} file(s) cached — no conversion needed.[/bold green]")
                    return [out for _, out, _ in cached_skipped_files]
                return []
        except Exception as e:
            # Cache failures must never break conversion
            try:
                console.print(f"[dim]Cache check failed ({e}), proceeding without cache.[/dim]")
            except Exception:
                pass
            # Ensure files list unchanged if cache init failed
            # (already filtered partially – if error after filtering, keep remaining)
            if 'remaining_after_cache' not in locals():
                pass

    final_files = []
    skipped_count = 0
    batch_start_time = time.perf_counter()
    success_count = 0
    fail_count = 0
    converted_files = []
    failed_files = []
    completed_files = set()
    
    if not interactive and not overwrite:
        skip = True

    conflicts = []
    for f in files:
        output = target_map.get(f, get_expected_output_path(f, target_format, output_dir=out_dir_path))
        if (output.exists() or output.is_symlink()) and not _is_same_path(output, f):
            conflicts.append((f, output))

    keep_all = False
    
    try:
        if len(conflicts) > 1 and not overwrite and not skip:
            is_mock = (console.__class__.__name__ == 'MockConsole')
            if HAS_RICH and not is_mock:
                table = Table(title="\n[bold yellow]⚠ Collision Preview: The following files already exist[/bold yellow]", show_header=True, header_style="bold magenta")
                table.add_column("Source File", style="cyan")
                table.add_column("Existing Output File", style="green")
                table.add_column("Size", justify="right")
                table.add_column("Last Modified", justify="right")
                
                for src, out in conflicts:
                    try:
                        stat = out.stat()
                        mtime = datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                        size = stat.st_size
                        for unit in ['B', 'KB', 'MB', 'GB']:
                            if size < 1024:
                                size_str = f"{size:.1f} {unit}"
                                break
                            size /= 1024
                        else:
                            size_str = f"{size:.1f} TB"
                    except Exception:
                        size_str = "Unknown"
                        mtime = "Unknown"
                    table.add_row(src.name, out.name, size_str, mtime)
                
                console.print(table)
            else:
                console.print("\n[bold yellow]⚠ Collision Preview: The following files already exist[/bold yellow]")
                console.print(f"   {'Source File':<30} | {'Existing Output':<30} | {'Size':<10} | {'Last Modified'}")
                console.print(f"   {'-'*90}")
                for src, out in conflicts:
                    try:
                        stat = out.stat()
                        mtime = datetime.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                        size = stat.st_size
                        for unit in ['B', 'KB', 'MB', 'GB']:
                            if size < 1024:
                                size_str = f"{size:.1f} {unit}"
                                break
                            size /= 1024
                        else:
                            size_str = f"{size:.1f} TB"
                    except Exception:
                        size_str = "Unknown"
                        mtime = "Unknown"
                    console.print(f"   {src.name:<30} | {out.name:<30} | {size_str:<10} | {mtime}")



        approved_overwrites = set()

        def _make_keep_both_target(orig_f, existing_out):
            counter = 1
            stem = orig_f.stem
            suffix = orig_f.suffix
            dest_parent = existing_out.parent
            src_fmt = normalize_format_alias(suffix.lower()[1:])
            is_pdf_imgs = (src_fmt == "PDF" and target_format in ("JPG", "PNG", "TIF", "BMP"))
            target_suffix = f".{target_format.lower()}"
            while True:
                if is_pdf_imgs:
                    candidate_output = dest_parent / f"{stem} ({counter})_images"
                else:
                    candidate_output = dest_parent / f"{stem} ({counter}){target_suffix}"
                if (
                    not candidate_output.exists()
                    and not candidate_output.is_symlink()
                    and not any(_is_same_path(candidate_output, t) for t in target_map.values())
                ):
                    break
                counter += 1

            final_files.append(orig_f)
            target_map[orig_f] = candidate_output
            return candidate_output

        for f in files:
            output = target_map.get(f, get_expected_output_path(f, target_format, output_dir=out_dir_path))
            is_conflict = (output.exists() or output.is_symlink()) and not _is_same_path(output, f)
            if is_conflict and not overwrite and not skip and not keep_all:
                console.print(f"\n[bold yellow]⚠  File already exists: {output.name}[/bold yellow]")
                console.print("   [bold]\\[o][/bold] Overwrite   [bold]\\[s][/bold] Skip   [bold]\\[k][/bold] Keep both   [bold]\\[c][/bold] Cancel")
                console.print("   [dim](Or hold SHIFT for all: \\[O] Overwrite All  \\[S] Skip All  \\[K] Keep All)[/dim]")
                
                while True:
                    choice = get_char("   Choice: ")
                    if choice == 'o':
                        console.print()
                        approved_overwrites.add(f)
                        final_files.append(f)
                        break
                    elif choice == 'O':
                        console.print()
                        overwrite = True
                        final_files.append(f)
                        break
                    elif choice == 's':
                        console.print()
                        break
                    elif choice == 'S':
                        console.print()
                        skip = True
                        break
                    elif choice == 'k':
                        console.print()
                        candidate_output = _make_keep_both_target(f, output)
                        if candidate_output is not None:
                            console.print(f"   [dim]Will save as: {candidate_output.name}[/dim]")
                        break
                    elif choice == 'K':
                        console.print()
                        keep_all = True
                        candidate_output = _make_keep_both_target(f, output)
                        if candidate_output is not None:
                            console.print(f"   [dim]Will save as: {candidate_output.name}[/dim]")
                        break
                    elif choice.lower() == 'c':
                        console.print()
                        console.print("[yellow]Operation cancelled.[/yellow]")
                        return []
                    else:
                        console.print(" [dim]Invalid choice[/dim]")
                        time.sleep(0.5)
            elif is_conflict:
                if overwrite:
                    final_files.append(f)
                elif keep_all:
                    _make_keep_both_target(f, output)
            else:
                final_files.append(f)
        
        skipped_count = len(files) - len(final_files)
        if skipped_count > 0:
            if skipped_out_list is not None:
                for orig_f in files:
                    if orig_f not in final_files:
                        skipped_out_list.append(str(orig_f.resolve()))
            if skip:
                console.print(f"[dim]Skipped {skipped_count} already existing files.[/dim]")
                
        files = final_files
        
        if not files:
            console.print("[bold green]All files already exist and were skipped.[/bold green]")
            return []

        num_files = len(files)
        if interactive and num_files > 50:
            console.print(f"\n[bold yellow]Found {num_files} files. Proceed? (y/n)[/bold yellow]")
            choice = get_char("   Choice: ")
            console.print()
            if choice.lower() != 'y':
                console.print("[yellow]Operation cancelled.[/yellow]")
                return []

        if not conv.prepare_conversion(
            {f.suffix.lstrip(".").upper() for f in files}, target_format,
            interactive=interactive, md_pdf_mode=md_pdf_mode, strip_metadata=strip_metadata,
            ocr=ocr, stt=stt, model=model,
        ):
            return []

        console.print(f"[bold cyan]Found {num_files} files to convert...[/bold cyan]")
        
        if jobs is None:
            is_stt_batch = bool(stt) or (target_format in ("TXT", "SRT", "VTT", "MD") and any(f.suffix.lower() in {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".mp4", ".mov", ".mkv", ".webm", ".avi"} for f in files))
            is_gpu_video = (not is_stt_batch) and (hwaccel != "none") and (target_format in ("MP4", "MOV", "MKV", "AVI"))
            jobs = get_optimal_workers(len(files), is_gpu_heavy=is_gpu_video, is_stt=is_stt_batch)
        else:
            try:
                jobs = int(jobs)
            except (TypeError, ValueError):
                jobs = 0
            if jobs <= 0:
                console.print("[bold red]Error: --jobs must be a positive integer (>= 1).[/bold red]")
                return []
            
        success_count = 0
        fail_count = 0
        batch_start_time = time.perf_counter()
        converted_files = []
        failed_files = []
        completed_files = set()

        for f in files:
            if f not in target_map:
                target_map[f] = get_expected_output_path(f, target_format, output_dir=out_dir_path)

        # Schedule largest files first to minimize tail stragglers in parallel batches
        def _safe_file_size(p: Path) -> int:
            try:
                return p.stat().st_size
            except OSError:
                return 0

        scheduled_files = sorted(files, key=_safe_file_size, reverse=True) if len(files) > 1 else list(files)
        effective_jobs = min(jobs, len(scheduled_files)) if scheduled_files else 1
        child_threads = compute_child_thread_limit(effective_jobs)
        pending_cache_saves = 0
        _CACHE_FLUSH_INTERVAL = 50

        def _submit_batch(executor):
            proc_kwargs = {}
            if out_dir_path:
                proc_kwargs["output_dir"] = out_dir_path
            futures = {}
            for f in scheduled_files:
                ctx = contextvars.copy_context()
                if child_threads is not None:
                    ctx.run(CURRENT_CHILD_THREADS.set, child_threads)
                exp_target = target_map.get(f)
                kw = dict(proc_kwargs)
                if out_dir_path:
                    kw["overwrite"] = overwrite or (f in approved_overwrites)
                if exp_target and not _is_same_path(exp_target, get_expected_output_path(f, target_format, output_dir=out_dir_path)):
                    kw["explicit_output_file"] = exp_target
                    kw["overwrite"] = overwrite or (f in approved_overwrites)
                fut = executor.submit(
                    ctx.run, process_single_file, conv, f, target_format,
                    fps, bitrate, md_pdf_mode, strip_metadata, ocr, stt,
                    model, language, hwaccel, dpi, **kw
                )
                futures[fut] = f
            return futures

        params_for_cache_resolved = params_for_cache if 'params_for_cache' in locals() else {
            "target": target_format,
            "fps": fps,
            "bitrate": bitrate,
            "md_pdf_mode": md_pdf_mode,
            "strip_metadata": strip_metadata,
            "ocr": ocr,
            "stt": stt,
            "model": model,
            "language": language,
            "dpi": dpi,
        }

        def _save_to_cache(orig_file, out_path):
            nonlocal pending_cache_saves
            if use_cache and cache_mgr:
                try:
                    cache_mgr.save(orig_file, out_path, params_for_cache_resolved, commit=False)
                    pending_cache_saves += 1
                    if pending_cache_saves >= _CACHE_FLUSH_INTERVAL:
                        cache_mgr.flush()
                        pending_cache_saves = 0
                except Exception:
                    pass

        if HAS_RICH:
            actual_source_formats = sorted(list(set(f.suffix.lower()[1:].upper() for f in files if f.suffix)))
            if not actual_source_formats:
                actual_source_formats = [fmt.upper() for fmt in source_formats]
            source_label = " + ".join(actual_source_formats) if actual_source_formats else "Files"
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console
            ) as progress:
                task = progress.add_task(f"{source_label} → {target_format}...", total=len(files))
                
                with concurrent.futures.ThreadPoolExecutor(max_workers=effective_jobs) as executor:
                    futures = _submit_batch(executor)
                    
                    try:
                        for future in concurrent.futures.as_completed(futures):
                            if is_current_request_cancelled():
                                for remaining_fut in futures:
                                    remaining_fut.cancel()
                                break
                            orig_file = futures[future]
                            completed_files.add(orig_file)
                            name, success, error, duration = future.result()
                            if success:
                                success_count += 1
                                out_path = target_map.get(orig_file, get_expected_output_path(orig_file, target_format, output_dir=out_dir_path))
                                converted_files.append(out_path)
                                if isinstance(success_map, dict):
                                    if not _is_same_path(out_path, orig_file):
                                        success_map[out_path] = orig_file
                                _save_to_cache(orig_file, out_path)
                                
                                if error != "Skipped (Same format)":
                                    progress.console.print(f" [bold green]✓[/bold green] {escape(name)} [dim]→ {duration:.1f}s[/dim]")
                            else:
                                fail_count += 1
                                failed_files.append(orig_file)
                                if failed_details is not None:
                                    failed_details.append({"file": str(orig_file), "name": name, "error": error})
                                error_lines = error.strip().splitlines()
                                if len(error_lines) > 1:
                                    formatted_error = error_lines[0] + "\n" + "\n".join("   " + line for line in error_lines[1:])
                                else:
                                    formatted_error = error.strip()
                                progress.console.print(f" [bold red]✗[/bold red] {escape(name)}: [dim]{escape(formatted_error)} ({duration:.1f}s)[/dim]")
                            progress.update(task, advance=1)
                    except KeyboardInterrupt:
                        for fut in futures:
                            fut.cancel()
                        raise
        else:
            # Parallel execution even on systems without rich
            with concurrent.futures.ThreadPoolExecutor(max_workers=effective_jobs) as executor:
                futures = _submit_batch(executor)
                try:
                    for future in concurrent.futures.as_completed(futures):
                        if is_current_request_cancelled():
                            for remaining_fut in futures:
                                remaining_fut.cancel()
                            break
                        orig_file = futures[future]
                        completed_files.add(orig_file)
                        name, success, error, duration = future.result()
                        if success:
                            success_count += 1
                            out_path = target_map.get(orig_file, get_expected_output_path(orig_file, target_format, output_dir=out_dir_path))
                            converted_files.append(out_path)
                            if isinstance(success_map, dict):
                                if not _is_same_path(out_path, orig_file):
                                    success_map[out_path] = orig_file
                            _save_to_cache(orig_file, out_path)
                            
                            if error != "Skipped (Same format)":
                                console.print(f" > {escape(name)}... [bold green]DONE[/bold green] [dim]({duration:.1f}s)[/dim]")
                        else:
                            fail_count += 1
                            failed_files.append(orig_file)
                            if failed_details is not None:
                                failed_details.append({"file": str(orig_file), "name": name, "error": error})
                            console.print(f" > {escape(name)}... [bold red]FAILED[/bold red] [dim]({duration:.1f}s)[/dim]")
                            if error:
                                error_lines = error.strip().splitlines()
                                formatted_error = "\n".join("   " + line for line in error_lines)
                                console.print(f"[dim]{escape(formatted_error)}[/dim]")
                except KeyboardInterrupt:
                    for fut in futures:
                        fut.cancel()
                    raise
    except MissingDependencyError as e:
        failed_files.extend(f for f in files if f not in failed_files)
        if failed_details is not None:
            for f in files:
                if not any(fd.get("file") == str(f) for fd in failed_details):
                    failed_details.append({"file": str(f), "name": f.name, "error": str(e)})
        raise
    except KeyboardInterrupt:
        # For fallback mode or general handling, gather remaining uncompleted files
        for f in files:
            if f not in completed_files:
                failed_files.append(f)
        raise
    finally:
        if failed_files:
            save_failed_run(failed_files, source_formats, target_format, fps, bitrate, md_pdf_mode, strip_metadata, use_cache=use_cache,
                            ocr=ocr, stt=stt, model=model, language=language, hwaccel=hwaccel, dpi=dpi)
        else:
            clear_failed_run()

        if use_cache and cache_mgr:
            try:
                cache_mgr.close()
            except Exception:
                pass
            
    total_time = time.perf_counter() - batch_start_time
    summary_parts = [
        f"[bold green]✓ {success_count} converted[/bold green]",
        f"[bold red]✗ {fail_count} failed[/bold red]"
    ]
    if cached_count > 0:
        summary_parts.append(f"[bold cyan]↷ {cached_count} cached[/bold cyan]")
    total_skipped_count = skipped_count + same_format_skipped_count
    if total_skipped_count > 0:
        summary_parts.append(f"[bold yellow]↷ {total_skipped_count} skipped[/bold yellow]")
    summary_parts.append(f"[bold cyan]⏱ {total_time:.1f}s total[/bold cyan]")
    
    console.print(f"\n{', '.join(summary_parts)}")

    # Include cached outputs in returned list so post-move/undo sees them
    if use_cache and cached_skipped_files:
        try:
            cached_outs = [out for _, out, _ in cached_skipped_files]
            # Avoid duplicates if some were reconverted (shouldn't happen)
            for co in cached_outs:
                if co not in converted_files:
                    converted_files.append(co)
        except Exception:
            pass
    
    if failed_files and interactive and sys.stdin.isatty():
        console.print(f"\n[bold yellow]Retry {len(failed_files)} failed file(s)? (y/n): [/bold yellow]", end="")
        choice = get_char("")
        if choice.lower() == 'y':
            console.print("\n[bold cyan]Retrying failed files...[/bold cyan]")
            retry_paths = [str(f) for f in failed_files]
            retry_converted = process(
                conv, console, get_char, source_formats, target_format, retry_paths,
                fps=fps, bitrate=bitrate, jobs=jobs, overwrite=overwrite, skip=skip,
                md_pdf_mode=md_pdf_mode, strip_metadata=strip_metadata, interactive=interactive, ocr=ocr,
                success_map=success_map, use_cache=use_cache, stt=stt, model=model,
                language=language, hwaccel=hwaccel, dpi=dpi, output_dir=output_dir, failed_details=failed_details
            )
            converted_files.extend(retry_converted)
            
    return converted_files


def prompt_move_files(console, get_char, get_input, file_paths, original_files=None):
    """
    Prompts user for post-conversion options: delete original files, undo (trash outputs), or quit.
    """
    if not file_paths:
        get_char("\nPress any key to continue...")
        return

    console.print("\n[bold yellow]Post-Convert Options:[/bold yellow]")
    if original_files:
        console.print(" [bold cyan]D.[/bold cyan] Delete original files")
    console.print(" [bold cyan]U.[/bold cyan] Undo")
    console.print(" [bold cyan]Q.[/bold cyan] Quit")
    choice = get_char("\nSelect Option (or any other key to continue): ")
    
    def _trash_or_delete_batch(target_paths):
        existing_objs = []
        for path in target_paths:
            path_obj = Path(os.path.expanduser(path))
            if path_obj.exists() or path_obj.is_symlink():
                existing_objs.append(path_obj)
        if not existing_objs:
            return 0
        if send_to_trash is _ORIG_SEND_TO_TRASH and len(existing_objs) > 1:
            trash_results = send_many_to_trash(existing_objs)
        else:
            trash_results = {p: send_to_trash(p) for p in existing_objs}
        count = 0
        for path_obj in existing_objs:
            if trash_results.get(path_obj):
                count += 1
            else:
                try:
                    if path_obj.is_dir() and not path_obj.is_symlink():
                        shutil.rmtree(path_obj)
                    else:
                        path_obj.unlink()
                    count += 1
                except Exception as e:
                    console.print(f"[bold red]Error deleting {path_obj.name}: {e}[/bold red]")
        return count

    if choice.lower() == 'd' and original_files:
        deleted_count = _trash_or_delete_batch(original_files)
        if deleted_count > 0:
            console.print(f"[bold green]Successfully deleted {deleted_count} original file(s) (moved to Trash).[/bold green]")
        else:
            console.print("[yellow]No original files were deleted.[/yellow]")
        get_char("\nPress any key to continue...")
    elif choice.lower() == 'u':
        undone_count = _trash_or_delete_batch(file_paths)
        if undone_count > 0:
            console.print(f"[bold green]Successfully undone conversion. Trashed {undone_count} file(s).[/bold green]")
        else:
            console.print("[yellow]No files were undone.[/yellow]")
        get_char("\nPress any key to continue...")
    elif choice.lower() == 'q':
        console.print()
        import sys
        sys.exit(0)
    else:
        console.print()


def process_stream(conv, console, source_format, target_format, input_path=None, output_path=None, to_stdout=False, fps=None, bitrate=None, md_pdf_mode=None, strip_metadata=False, ocr=False, stt=False, model="base", language=None, hwaccel="auto"):
    """
    Processes stream-based conversion (stdin/stdout or Unix pipe).
    Reads binary input from sys.stdin.buffer (or input file) to a temporary file,
    executes single-file conversion via conv.process_single_file,
    and outputs result to sys.stdout.buffer or output_path.
    """
    if not conv.prepare_conversion([source_format], target_format, interactive=False,
                                   md_pdf_mode=md_pdf_mode, strip_metadata=strip_metadata,
                                   ocr=ocr, stt=stt, model=model):
        return False

    tmp_dir = get_convergent_tmp_dir()

    unique_id = uuid.uuid4().hex
    source_ext = source_format.lower()
    target_ext = target_format.lower()

    temp_source = tmp_dir / f"stream_in_{unique_id}.{source_ext}"
    temp_target = temp_source.with_suffix(f".{target_ext}")

    try:
        if not input_path or input_path == "-":
            with open(temp_source, "wb") as f_out:
                shutil.copyfileobj(sys.stdin.buffer, f_out)
        else:
            shutil.copy2(os.path.expanduser(input_path), temp_source)

        if not temp_source.exists() or temp_source.stat().st_size == 0:
            console.print("[bold red]Error: Received empty input data from stream/file.[/bold red]")
            return False

        fname, success, err, duration = conv.process_single_file(
            temp_source,
            target_format.upper(),
            fps=fps,
            bitrate=bitrate,
            md_pdf_mode=md_pdf_mode,
            strip_metadata=strip_metadata,
            ocr=ocr,
            stt=stt,
            model=model,
            language=language,
            hwaccel=hwaccel
        )

        if not success:
            console.print(f"[bold red]Stream conversion failed: {err}[/bold red]")
            return False

        if temp_target.is_dir():
            if to_stdout:
                console.print("[bold red]Error: Conversion generated multiple output files (directory output), which cannot be streamed to stdout. Please specify an output path.[/bold red]")
                return False
            elif output_path and output_path != "-":
                out_dest = Path(os.path.expanduser(output_path)).resolve()
                if out_dest.exists():
                    send_to_trash(out_dest)
                shutil.copytree(temp_target, out_dest)
                console.print(f"[bold green]✓ Converted stream to directory {out_dest}[/bold green]")
                return True

        if not temp_target.exists():
            console.print("[bold red]Stream conversion succeeded but output temp file was not created.[/bold red]")
            return False

        if to_stdout:
            with open(temp_target, "rb") as f_in:
                shutil.copyfileobj(f_in, sys.stdout.buffer)
                sys.stdout.buffer.flush()
        elif output_path and output_path != "-":
            out_dest = Path(os.path.expanduser(output_path)).resolve()
            out_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(temp_target, out_dest)
            console.print(f"[bold green]✓ Converted stream to {out_dest}[/bold green]")
        else:
            with open(temp_target, "rb") as f_in:
                shutil.copyfileobj(f_in, sys.stdout.buffer)
                sys.stdout.buffer.flush()

        return True
    except Exception as e:
        console.print(f"[bold red]Stream processing error: {e}[/bold red]")
        return False
    finally:
        try:
            if temp_source.exists():
                temp_source.unlink()
            if temp_target.exists():
                if temp_target.is_dir():
                    shutil.rmtree(temp_target)
                else:
                    temp_target.unlink()
        except Exception:
            pass

