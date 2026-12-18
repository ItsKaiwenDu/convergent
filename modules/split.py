import os
import re
import time
import uuid
import shutil
import tempfile
import subprocess
import concurrent.futures
from pathlib import Path
import contextvars
from typing import List, Dict, Any, Optional
from customs.console import console, get_input, get_char, create_progress
from customs.run_command import (
    CURRENT_CHILD_THREADS,
    apply_ffmpeg_thread_limit,
    compute_child_thread_limit,
    is_current_request_cancelled,
    run_command,
    send_to_trash,
    which_cached,
)
from customs.hwaccel import get_video_encoder, get_hwaccel_cmd_parts, get_optimal_workers
from modules.pdf_engine import (
    get_pdf_page_count_fast,
    split_pdf_pages_fast,
    split_pdf_ranges_fast,
)

CURRENT_SPLIT_FAILED_PARTS: contextvars.ContextVar[Optional[List[Dict[str, Any]]]] = contextvars.ContextVar("CURRENT_SPLIT_FAILED_PARTS", default=None)
LAST_SPLIT_FAILED_PARTS = []
CURRENT_SPLIT_GENERATED_FILES: contextvars.ContextVar[Optional[List[str]]] = contextvars.ContextVar("CURRENT_SPLIT_GENERATED_FILES", default=None)
LAST_SPLIT_GENERATED_FILES: List[str] = []

def reset_split_diagnostics():
    global LAST_SPLIT_FAILED_PARTS, LAST_SPLIT_GENERATED_FILES
    LAST_SPLIT_FAILED_PARTS = []
    CURRENT_SPLIT_FAILED_PARTS.set([])
    LAST_SPLIT_GENERATED_FILES = []
    CURRENT_SPLIT_GENERATED_FILES.set([])

def record_split_failed_parts(failed_parts):
    global LAST_SPLIT_FAILED_PARTS
    parts = list(failed_parts)
    LAST_SPLIT_FAILED_PARTS = parts
    CURRENT_SPLIT_FAILED_PARTS.set(parts)

def get_split_failed_parts() -> List[Dict[str, Any]]:
    parts = CURRENT_SPLIT_FAILED_PARTS.get()
    return list(parts) if parts else list(LAST_SPLIT_FAILED_PARTS)

def record_split_generated_file(file_path):
    global LAST_SPLIT_GENERATED_FILES
    p_str = str(file_path)
    LAST_SPLIT_GENERATED_FILES.append(p_str)
    cur = CURRENT_SPLIT_GENERATED_FILES.get()
    if cur is None:
        CURRENT_SPLIT_GENERATED_FILES.set([p_str])
    else:
        cur.append(p_str)

def get_split_generated_files() -> List[str]:
    files = CURRENT_SPLIT_GENERATED_FILES.get()
    return list(files) if files is not None else list(LAST_SPLIT_GENERATED_FILES)

def required_dependencies(kind):
    if kind in ("docx", "pptx"):
        from modules.doc import required_dependencies as document_dependencies
        return document_dependencies(kind.upper(), "PDF") + ["ghostscript"]
    return ["ghostscript"] if kind == "pdf" else ["ffmpeg"]


def _run_split_tasks_parallel(
    tasks,
    *,
    interactive: bool = False,
    is_gpu_heavy: bool = False,
    default_error: str = "Failed to generate segment",
) -> bool:
    """
    Runs split part tasks concurrently (when len(tasks) > 1), preserving
    deterministic part order for record_split_generated_file / failed_parts
    and respecting request cancellation and child thread limits.

    Each task is a tuple: (part_idx, display_label, run_fn, out_file).
    Returns True if at least one part succeeded.
    """
    if not tasks:
        record_split_failed_parts([])
        return False

    any_success = False
    failed_parts: List[Dict[str, Any]] = []

    if len(tasks) == 1:
        part_idx, label, run_fn, out_file = tasks[0]
        if not is_current_request_cancelled():
            with create_progress(console_obj=console, enabled=interactive, show_remaining=False) as progress:
                task = progress.add_task(f"Splitting {label}...", total=None)
                success, err = run_fn()
                if success and out_file.exists():
                    progress.update(task, total=1, completed=1)
            if success and out_file.exists():
                record_split_generated_file(out_file)
                if interactive:
                    console.print(f" [bold green]✓[/bold green] {label}: [bold green]DONE[/bold green]")
                any_success = True
            else:
                failed_parts.append({"part": part_idx, "error": err or default_error})
                if interactive:
                    console.print(f" [bold red]✗[/bold red] {label}: [bold red]FAILED[/bold red]")
        record_split_failed_parts(failed_parts)
        return any_success

    workers = get_optimal_workers(len(tasks), is_gpu_heavy=is_gpu_heavy)
    parent_cap = CURRENT_CHILD_THREADS.get()
    local_cap = compute_child_thread_limit(workers)
    if parent_cap is not None and local_cap is not None:
        effective_cap = min(parent_cap, local_cap)
    else:
        effective_cap = local_cap if local_cap is not None else parent_cap

    def _run_one(fn):
        if is_current_request_cancelled():
            return False, "Operation cancelled.", True
        ok, err = fn()
        return ok, err, False

    results_by_pos: Dict[int, Any] = {}
    with create_progress(console_obj=console, enabled=interactive) as progress:
        prog_task = progress.add_task("Splitting...", total=len(tasks))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_pos = {}
            for pos, (_part_idx, _label, run_fn, _out_file) in enumerate(tasks):
                if is_current_request_cancelled():
                    break
                ctx = contextvars.copy_context()
                if effective_cap is not None:
                    ctx.run(CURRENT_CHILD_THREADS.set, effective_cap)
                fut = executor.submit(ctx.run, _run_one, run_fn)
                future_to_pos[fut] = pos

            for fut in concurrent.futures.as_completed(future_to_pos):
                pos = future_to_pos[fut]
                try:
                    results_by_pos[pos] = fut.result()
                except Exception as exc:
                    results_by_pos[pos] = (False, str(exc), False)
                progress.advance(prog_task)
                if is_current_request_cancelled():
                    for rem in future_to_pos:
                        rem.cancel()

    for pos, (part_idx, label, _run_fn, out_file) in enumerate(tasks):
        if pos not in results_by_pos:
            continue
        success, err, skipped_cancelled = results_by_pos[pos]
        if skipped_cancelled:
            continue
        if success and out_file.exists():
            record_split_generated_file(out_file)
            if interactive:
                console.print(f" [bold green]✓[/bold green] {label}: [bold green]DONE[/bold green]")
            any_success = True
        else:
            failed_parts.append({"part": part_idx, "error": err or default_error})
            if interactive:
                console.print(f" [bold red]✗[/bold red] {label}: [bold red]FAILED[/bold red]")

    record_split_failed_parts(failed_parts)
    return any_success


def get_pdf_page_count(path):
    return get_pdf_page_count_fast(path)

def get_media_duration(path):
    try:
        cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except:
        pass
    return 0.0

def format_seconds(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"

def parse_timestamp(ts):
    try:
        if isinstance(ts, (int, float)):
            return float(ts)
        ts_str = str(ts).strip()
        if ":" in ts_str:
            parts = ts_str.split(":")
            if len(parts) == 3:
                return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
            elif len(parts) == 2:
                return float(parts[0]) * 60 + float(parts[1])
        return float(ts_str)
    except:
        return None

def parse_page_ranges(input_ranges, total_pages):
    """
    Parse page ranges from a string (e.g. '1-5, 6-10') or list of tuples/lists.
    Returns list of (start_page, end_page) tuples (1-indexed).
    """
    ranges = []
    if isinstance(input_ranges, str):
        parts = [p.strip() for p in input_ranges.split(',') if p.strip()]
    elif isinstance(input_ranges, (list, tuple)):
        parts = input_ranges
    else:
        return []

    for part in parts:
        try:
            if isinstance(part, (list, tuple)) and len(part) == 2:
                start, end = int(part[0]), int(part[1])
            elif isinstance(part, str) and '-' in part:
                s_str, e_str = part.split('-', 1)
                start, end = int(s_str.strip()), int(e_str.strip())
            elif isinstance(part, (int, str)) and str(part).isdigit():
                start = end = int(part)
            else:
                continue
            if 1 <= start <= total_pages and 1 <= end <= total_pages and start <= end:
                ranges.append((start, end))
        except (ValueError, TypeError):
            continue
    return ranges

def parse_time_ranges(input_ranges, duration):
    """
    Parse time ranges from a string (e.g. '0-10, 00:01:00-00:02:00') or list of tuples.
    Returns list of (start_sec, end_sec) floats.
    """
    ranges = []
    if isinstance(input_ranges, str):
        parts = [p.strip() for p in input_ranges.split(',') if p.strip()]
    elif isinstance(input_ranges, (list, tuple)):
        parts = input_ranges
    else:
        return []

    for part in parts:
        if isinstance(part, (list, tuple)) and len(part) == 2:
            start = parse_timestamp(part[0])
            end = parse_timestamp(part[1])
        elif isinstance(part, str) and '-' in part:
            s_str, e_str = part.split('-', 1)
            start = parse_timestamp(s_str.strip())
            end = parse_timestamp(e_str.strip())
        else:
            continue
        if start is not None and end is not None and start >= 0 and end <= duration and start < end:
            ranges.append((start, end))
    return ranges

def split_pdf(
    path,
    mode="pages",
    ranges=None,
    num_parts=None,
    output_dir=None,
    interactive=True,
    display_name=None,
):
    reset_split_diagnostics()
    path_obj = Path(os.path.expanduser(path)).resolve()
    if not path_obj.is_file() or path_obj.suffix.lower() != ".pdf":
        if interactive:
            console.print(f"[bold red]Error: Could not find PDF at: [white]{path}[/white][/bold red]")
        return None
    
    total_pages = get_pdf_page_count(str(path_obj))
    if total_pages == 0:
        if interactive:
            console.print("[bold red]Error: Could not determine PDF page count or file is empty.[/bold red]")
        return None

    chosen_mode = str(mode).lower() if mode else "pages"

    if interactive:
        name_to_show = display_name or path_obj.name
        console.print(f"\n[bold yellow]Split Options for '{name_to_show}' ({total_pages} pages):[/bold yellow]")
        console.print(" [bold cyan]1.[/bold cyan] Individual Pages (every page becomes its own PDF)")
        console.print(" [bold cyan]2.[/bold cyan] Custom Split (e.g., 1-5, 6-10...)")
        console.print(" [bold cyan]3.[/bold cyan] Split into N parts")
        console.print(" [bold white]B[/bold white]. Back")
        user_choice = get_char("\nSelect Option: ")
        console.print()
        if user_choice.lower() == 'b':
            return None
        chosen_mode = user_choice

    if output_dir:
        out_directory = Path(os.path.expanduser(str(output_dir)))
    else:
        out_directory = path_obj.parent / f"{path_obj.stem}_split"
    out_directory.mkdir(parents=True, exist_ok=True)

    if chosen_mode in ('1', 'pages', 'all', 'individual', 'auto'):
        if interactive and total_pages > 50:
            console.print(f"\n[bold yellow]Found {total_pages} pages to split. Proceed? (y/n)[/bold yellow]")
            choice = get_char("   Choice: ")
            console.print()
            if choice.lower() != 'y':
                console.print("[yellow]Operation cancelled.[/yellow]")
                return None
        if interactive:
            console.print(f"[bold cyan]Splitting into {total_pages} individual pages...[/bold cyan]")
        with tempfile.TemporaryDirectory() as staging_dir_str:
            staging_dir = Path(staging_dir_str)
            with create_progress(console_obj=console, enabled=interactive, show_remaining=False) as progress:
                prog_task = progress.add_task(f"Splitting {total_pages} pages...", total=None)
                success, staged_files, error = split_pdf_pages_fast(path_obj, staging_dir)
                if is_current_request_cancelled():
                    return None
                if not (success and staged_files):
                    output_pattern = staging_dir / "page_%03d.pdf"
                    cmd = ["gs", "-sDEVICE=pdfwrite", "-o", str(output_pattern), str(path_obj)]
                    success, error = run_command(cmd)
                    if success:
                        staged_files = sorted(staging_dir.glob("page_*.pdf"))
                        if not staged_files:
                            success = False
                            error = error or "Ghostscript generated no split pages."
                if success and staged_files:
                    progress.update(prog_task, total=1, completed=1)
            if success and staged_files:
                for sf in staged_files:
                    target_f = out_directory / sf.name
                    shutil.move(str(sf), str(target_f))
                    record_split_generated_file(target_f)
                if interactive:
                    console.print(f"[bold green]Successfully split into {out_directory.name}/[/bold green]")
                return out_directory
            record_split_failed_parts([{"part": 1, "error": error or "Failed to split PDF"}])
            if interactive:
                console.print(f"[bold red]FAILED to split PDF[/bold red]")
            return None

    elif chosen_mode in ('2', 'ranges', 'range', 'custom'):
        if interactive:
            console.print(f"\n[bold yellow]Enter page ranges for each PDF separated by commas:[/bold yellow]")
            input_str = get_input("Page ranges: ")
            page_ranges = parse_page_ranges(input_str, total_pages)
            if not page_ranges:
                console.print("[bold red]Invalid page ranges provided.[/bold red]")
                return None
        else:
            page_ranges = parse_page_ranges(ranges, total_pages) if ranges else []
            if not page_ranges:
                return None

        range_specs = []
        labels_by_idx = {}
        tasks = []
        for idx, (start, end) in enumerate(page_ranges, 1):
            out_file = out_directory / f"part_{idx}_{start}-{end}.pdf"
            label = f"Part {idx} (Pages {start}-{end})"
            range_specs.append((idx, start, end, out_file))
            labels_by_idx[idx] = label
            cmd = ["gs", "-sDEVICE=pdfwrite", "-o", str(out_file), f"-dFirstPage={start}", f"-dLastPage={end}", str(path_obj)]
            tasks.append((idx, label, lambda c=cmd: run_command(c), out_file))

        handled, fast_results = split_pdf_ranges_fast(path_obj, range_specs)
        if handled:
            any_success = False
            failed_parts = []
            for part_idx, out_file, ok, err in fast_results:
                label = labels_by_idx[part_idx]
                if ok and out_file.exists():
                    record_split_generated_file(out_file)
                    if interactive:
                        console.print(f" [bold green]✓[/bold green] {label}: [bold green]DONE[/bold green]")
                    any_success = True
                else:
                    failed_parts.append({"part": part_idx, "error": err or "Failed to extract page range"})
                    if interactive:
                        console.print(f" [bold red]✗[/bold red] {label}: [bold red]FAILED[/bold red]")
            record_split_failed_parts(failed_parts)
        else:
            any_success = _run_split_tasks_parallel(
                tasks,
                interactive=interactive,
                default_error="Failed to extract page range",
            )

        if any_success:
            if interactive:
                console.print(f"\n[bold green]Custom split finished! Files are in {out_directory.name}/[/bold green]")
            return out_directory
        return None

    elif chosen_mode in ('3', 'parts', 'n_parts', 'num_parts', 'split_parts'):
        if interactive:
            num_str = get_input("Number of PDFs: ")
            try:
                parts_count = int(num_str)
                if parts_count < 1 or parts_count > total_pages:
                    raise ValueError
            except ValueError:
                console.print("[bold red]Invalid input.[/bold red]")
                return None
        else:
            try:
                parts_count = int(num_parts) if num_parts is not None else 2
                if parts_count < 1:
                    return None
                if parts_count > total_pages:
                    parts_count = total_pages
            except (ValueError, TypeError):
                return None

        base_size = total_pages // parts_count
        remainder = total_pages % parts_count
        current_page = 1
        range_specs = []
        labels_by_idx = {}
        tasks = []
        for i in range(parts_count):
            count = base_size + (1 if i < remainder else 0)
            end_page = current_page + count - 1
            out_file = out_directory / f"part_{i+1}_{current_page}-{end_page}.pdf"
            label = f"Part {i+1} (Pages {current_page}-{end_page})"
            range_specs.append((i + 1, current_page, end_page, out_file))
            labels_by_idx[i + 1] = label
            cmd = ["gs", "-sDEVICE=pdfwrite", "-o", str(out_file), f"-dFirstPage={current_page}", f"-dLastPage={end_page}", str(path_obj)]
            tasks.append((i + 1, label, lambda c=cmd: run_command(c), out_file))
            current_page = end_page + 1

        handled, fast_results = split_pdf_ranges_fast(path_obj, range_specs)
        if handled:
            any_success = False
            failed_parts = []
            for part_idx, out_file, ok, err in fast_results:
                label = labels_by_idx[part_idx]
                if ok and out_file.exists():
                    record_split_generated_file(out_file)
                    if interactive:
                        console.print(f" [bold green]✓[/bold green] {label}: [bold green]DONE[/bold green]")
                    any_success = True
                else:
                    failed_parts.append({"part": part_idx, "error": err or "Failed to extract page segment"})
                    if interactive:
                        console.print(f" [bold red]✗[/bold red] {label}: [bold red]FAILED[/bold red]")
            record_split_failed_parts(failed_parts)
        else:
            any_success = _run_split_tasks_parallel(
                tasks,
                interactive=interactive,
                default_error="Failed to extract page segment",
            )

        if any_success:
            if interactive:
                console.print(f"\n[bold green]Split finished! Files are in {out_directory.name}/[/bold green]")
            return out_directory
        return None

    return None

def _run_ffmpeg_segment_split(
    path_obj: Path,
    out_directory: Path,
    out_ext: str,
    *,
    segment_time: Optional[float] = None,
    segment_times: Optional[List[float]] = None,
    interactive: bool = False,
) -> Optional[Path]:
    """Splits media with FFmpeg's single-pass segment muxer in an isolated staging dir."""
    if is_current_request_cancelled():
        return None

    with tempfile.TemporaryDirectory() as staging_dir_str:
        staging_dir = Path(staging_dir_str)
        if segment_times is not None and len(segment_times) == 0:
            cmd = [
                "ffmpeg", "-i", str(path_obj),
                "-c", "copy", "-y", "-loglevel", "error",
                str(staging_dir / f"part_001{out_ext}"),
            ]
        else:
            output_pattern = staging_dir / f"part_%03d{out_ext}"
            cmd = ["ffmpeg", "-i", str(path_obj), "-c", "copy", "-f", "segment"]
            if segment_times is not None:
                times_arg = ",".join(f"{t:.6f}".rstrip("0").rstrip(".") for t in segment_times)
                cmd += ["-segment_times", times_arg]
            else:
                cmd += ["-segment_time", str(segment_time)]
            cmd += [
                "-segment_start_number", "1",
                "-reset_timestamps", "1",
                "-y", "-loglevel", "error",
                str(output_pattern),
            ]

        with create_progress(console_obj=console, enabled=interactive, show_remaining=False) as progress:
            prog_task = progress.add_task(f"Splitting {path_obj.name}...", total=None)
            success, error = run_command(cmd)
            if success:
                progress.update(prog_task, total=1, completed=1)
        if is_current_request_cancelled():
            return None

        if success:
            staged_files = sorted(staging_dir.glob(f"part_*{out_ext}"))
            if staged_files:
                for idx, sf in enumerate(staged_files, 1):
                    target_f = out_directory / sf.name
                    shutil.move(str(sf), str(target_f))
                    record_split_generated_file(target_f)
                    if interactive:
                        console.print(f" [bold green]✓[/bold green] Part {idx}: [bold green]DONE[/bold green]")
                if interactive:
                    console.print(f"\n[bold green]Split finished! Files are in {out_directory.name}/[/bold green]")
                return out_directory
            error = error or "FFmpeg generated no segments."

        record_split_failed_parts([{"part": 1, "error": error or "Failed to generate segments"}])
        if interactive:
            console.print("[bold red]FAILED to split file[/bold red]")
            if error:
                console.print(f"   [dim]{error.strip()}[/dim]")
        return None


def split_video(
    path,
    mode="interval",
    interval=None,
    ranges=None,
    num_parts=None,
    output_dir=None,
    interactive=True,
    accurate=False,
    hwaccel="auto",
):
    reset_split_diagnostics()
    path_obj = Path(os.path.expanduser(path)).resolve()
    video_exts = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
    if not path_obj.is_file() or path_obj.suffix.lower() not in video_exts:
        if interactive:
            console.print(f"[bold red]Error: Could not find video file at: [white]{path}[/white][/bold red]")
        return None
    
    duration = get_media_duration(path_obj)
    if duration == 0:
        if interactive:
            console.print("[bold red]Error: Could not determine video duration or file is empty.[/bold red]")
        return None
    
    out_ext = path_obj.suffix.lower()
    chosen_mode = str(mode).lower() if mode else "interval"

    if interactive:
        console.print(f"\n[bold yellow]Split Options for '{path_obj.name}' ({format_seconds(duration)}):[/bold yellow]")
        console.print(" [bold cyan]1.[/bold cyan] Fixed Segments (e.g., every 60 seconds)")
        console.print(" [bold cyan]2.[/bold cyan] Custom Range (e.g., 00:00:00-00:01:00)")
        console.print(" [bold cyan]3.[/bold cyan] Split into N parts")
        console.print(" [bold white]B[/bold white]. Back")
        
        user_choice = get_char("\nSelect Option: ")
        console.print()
        if user_choice.lower() == 'b':
            return None
        chosen_mode = user_choice

    if output_dir:
        out_directory = Path(os.path.expanduser(str(output_dir)))
    else:
        out_directory = path_obj.parent / f"{path_obj.stem}_split"
    out_directory.mkdir(parents=True, exist_ok=True)

    def _run_split_segment(seek_args, out_file, output_args=None):
        if not accurate:
            cmd = ["ffmpeg"] + seek_args + ["-i", str(path_obj)]
            if output_args:
                cmd += output_args
            cmd += ["-c", "copy", "-y", "-loglevel", "error", str(out_file)]
            return run_command(cmd)
        target_ext = out_ext.lstrip(".").upper()
        encoder, extra_flags, _ = get_video_encoder(target_ext, hwaccel)
        if not encoder:
            encoder = "libx264"
            extra_flags = ["-pix_fmt", "yuv420p"]
        pre_input_flags, extra_vf_filters, post_flags = get_hwaccel_cmd_parts(encoder, extra_flags)
        audio_codec = "libopus" if target_ext == "WEBM" else "aac"
        map_flags = ["-map", "0:v", "-map", "0:a?"]
        sub_flags = ["-map", "0:s?", "-c:s", "copy"] if target_ext == "MKV" else ["-sn"]
        cmd = ["ffmpeg"] + pre_input_flags + seek_args + ["-i", str(path_obj)] + map_flags
        if extra_vf_filters:
            cmd += ["-vf", ",".join(extra_vf_filters)]
        cmd += ["-c:v", encoder] + post_flags + ["-c:a", audio_codec] + sub_flags
        if output_args:
            cmd += output_args
        cmd += ["-y", "-loglevel", "error", str(out_file)]
        ok, err = run_command(apply_ffmpeg_thread_limit(cmd))
        if not ok and encoder != "libx264" and target_ext != "WEBM":
            fallback_cmd = [
                "ffmpeg", *seek_args, "-i", str(path_obj), *map_flags,
                "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                *sub_flags,
            ]
            if output_args:
                fallback_cmd += output_args
            fallback_cmd += ["-y", "-loglevel", "error", str(out_file)]
            return run_command(apply_ffmpeg_thread_limit(fallback_cmd))
        return ok, err
    
    if chosen_mode in ('1', 'interval', 'fixed', 'segments', 'auto'):
        if interactive:
            interval_str = get_input("Interval in seconds (e.g., 60): ")
            try:
                split_interval = float(interval_str)
                if split_interval <= 0:
                    raise ValueError
            except ValueError:
                console.print("[bold red]Invalid interval.[/bold red]")
                return None
        else:
            try:
                split_interval = float(interval) if interval is not None else 60.0
                if split_interval <= 0:
                    split_interval = 60.0
            except (ValueError, TypeError):
                split_interval = 60.0
        
        num_segments = int(duration // split_interval) + (1 if duration % split_interval > 0 else 0)
        
        if interactive and num_segments > 50:
            console.print(f"\n[bold yellow]Found {num_segments} segments to create. Proceed? (y/n)[/bold yellow]")
            choice = get_char("   Choice: ")
            console.print()
            if choice.lower() != 'y':
                console.print("[yellow]Operation cancelled.[/yellow]")
                return None

        if interactive:
            console.print(f"[bold cyan]Splitting into segments of {split_interval}s...[/bold cyan]")

        if not accurate:
            return _run_ffmpeg_segment_split(
                path_obj,
                out_directory,
                out_ext,
                segment_time=split_interval,
                interactive=interactive,
            )

        tasks = []
        for i in range(num_segments):
            start = i * split_interval
            out_file = out_directory / f"part_{i+1:03d}{out_ext}"
            seek = ["-ss", str(start)]
            out_args = ["-t", str(split_interval)]
            tasks.append((i + 1, f"Part {i+1}", lambda s=seek, o=out_file, oa=out_args: _run_split_segment(s, o, oa), out_file))
        any_success = _run_split_tasks_parallel(
            tasks,
            interactive=interactive,
            is_gpu_heavy=(hwaccel != "none"),
            default_error="Failed to generate segment",
        )

        if any_success:
            if interactive:
                console.print(f"\n[bold green]Split finished! Files are in {out_directory.name}/[/bold green]")
            return out_directory
        return None

    elif chosen_mode in ('2', 'ranges', 'range', 'custom'):
        if interactive:
            console.print(f"\n[bold yellow]Enter time ranges separated by commas (e.g., 0-10, 00:01:00-00:02:00):[/bold yellow]")
            input_str = get_input("Ranges: ")
            time_ranges = parse_time_ranges(input_str, duration)
            if not time_ranges:
                console.print("[bold red]Invalid time ranges provided.[/bold red]")
                return None
        else:
            time_ranges = parse_time_ranges(ranges, duration) if ranges else []
            if not time_ranges:
                return None
            
        tasks = []
        for idx, (start, end) in enumerate(time_ranges, 1):
            out_file = out_directory / f"part_{idx}_{int(start)}-{int(end)}{out_ext}"
            if accurate:
                seek = ["-ss", str(start)]
                out_args = ["-t", str(max(0.0, float(end) - float(start)))]
            else:
                seek = ["-ss", str(start), "-to", str(end)]
                out_args = None
            label = f"Part {idx} ({format_seconds(start)} to {format_seconds(end)})"
            tasks.append((idx, label, lambda s=seek, o=out_file, oa=out_args: _run_split_segment(s, o, oa), out_file))
        any_success = _run_split_tasks_parallel(
            tasks,
            interactive=interactive,
            is_gpu_heavy=(accurate and hwaccel != "none"),
            default_error="Failed to generate segment",
        )

        if any_success:
            if interactive:
                console.print(f"\n[bold green]Custom split finished! Files are in {out_directory.name}/[/bold green]")
            return out_directory
        return None

    elif chosen_mode in ('3', 'parts', 'n_parts', 'num_parts', 'split_parts'):
        if interactive:
            num_str = get_input("Number of parts: ")
            try:
                parts_count = int(num_str)
                if parts_count < 1:
                    raise ValueError
            except ValueError:
                console.print("[bold red]Invalid input.[/bold red]")
                return None
        else:
            try:
                parts_count = int(num_parts) if num_parts is not None else 2
                if parts_count < 1:
                    return None
            except (ValueError, TypeError):
                return None
            
        split_interval = duration / parts_count
        if interactive and parts_count > 50:
            console.print(f"\n[bold yellow]Found {parts_count} parts to create. Proceed? (y/n)[/bold yellow]")
            choice = get_char("   Choice: ")
            console.print()
            if choice.lower() != 'y':
                console.print("[yellow]Operation cancelled.[/yellow]")
                return None

        if interactive:
            console.print(f"[bold cyan]Splitting into {parts_count} equal parts (~{split_interval:.2f}s each)...[/bold cyan]")

        if not accurate:
            split_points = [i * split_interval for i in range(1, parts_count)]
            return _run_ffmpeg_segment_split(
                path_obj,
                out_directory,
                out_ext,
                segment_times=split_points,
                interactive=interactive,
            )

        tasks = []
        for i in range(parts_count):
            start = i * split_interval
            out_file = out_directory / f"part_{i+1:03d}{out_ext}"
            seek = ["-ss", str(start)]
            out_args = ["-t", str(split_interval)]
            tasks.append((i + 1, f"Part {i+1}", lambda s=seek, o=out_file, oa=out_args: _run_split_segment(s, o, oa), out_file))
        any_success = _run_split_tasks_parallel(
            tasks,
            interactive=interactive,
            is_gpu_heavy=(hwaccel != "none"),
            default_error="Failed to generate segment",
        )

        if any_success:
            if interactive:
                console.print(f"\n[bold green]Split finished! Files are in {out_directory.name}/[/bold green]")
            return out_directory
        return None

    return None

def split_audio(
    path,
    mode="interval",
    interval=None,
    ranges=None,
    num_parts=None,
    output_dir=None,
    interactive=True,
):
    reset_split_diagnostics()
    path_obj = Path(os.path.expanduser(path)).resolve()
    audio_exts = {".mp3", ".wav", ".aac", ".flac", ".m4a", ".ogg"}
    if not path_obj.is_file() or path_obj.suffix.lower() not in audio_exts:
        if interactive:
            console.print(f"[bold red]Error: Could not find audio file at: [white]{path}[/white][/bold red]")
        return None
    
    duration = get_media_duration(path_obj)
    if duration == 0:
        if interactive:
            console.print("[bold red]Error: Could not determine audio duration or file is empty.[/bold red]")
        return None
    
    out_ext = path_obj.suffix.lower()
    chosen_mode = str(mode).lower() if mode else "interval"

    if interactive:
        console.print(f"\n[bold yellow]Split Options for '{path_obj.name}' ({format_seconds(duration)}):[/bold yellow]")
        console.print(" [bold cyan]1.[/bold cyan] Fixed Segments (e.g., every 60 seconds)")
        console.print(" [bold cyan]2.[/bold cyan] Custom Range (e.g., 00:00:00-00:01:00)")
        console.print(" [bold cyan]3.[/bold cyan] Split into N parts")
        console.print(" [bold white]B[/bold white]. Back")
        
        user_choice = get_char("\nSelect Option: ")
        console.print()
        if user_choice.lower() == 'b':
            return None
        chosen_mode = user_choice
        
    if output_dir:
        out_directory = Path(os.path.expanduser(str(output_dir)))
    else:
        out_directory = path_obj.parent / f"{path_obj.stem}_split"
    out_directory.mkdir(parents=True, exist_ok=True)
    
    if chosen_mode in ('1', 'interval', 'fixed', 'segments', 'auto'):
        if interactive:
            interval_str = get_input("Interval in seconds (e.g., 60): ")
            try:
                split_interval = float(interval_str)
                if split_interval <= 0:
                    raise ValueError
            except ValueError:
                console.print("[bold red]Invalid interval.[/bold red]")
                return None
        else:
            try:
                split_interval = float(interval) if interval is not None else 60.0
                if split_interval <= 0:
                    split_interval = 60.0
            except (ValueError, TypeError):
                split_interval = 60.0
        
        num_segments = int(duration // split_interval) + (1 if duration % split_interval > 0 else 0)
        
        if interactive and num_segments > 50:
            console.print(f"\n[bold yellow]Found {num_segments} segments to create. Proceed? (y/n)[/bold yellow]")
            choice = get_char("   Choice: ")
            console.print()
            if choice.lower() != 'y':
                console.print("[yellow]Operation cancelled.[/yellow]")
                return None

        if interactive:
            console.print(f"[bold cyan]Splitting into segments of {split_interval}s...[/bold cyan]")

        return _run_ffmpeg_segment_split(
            path_obj,
            out_directory,
            out_ext,
            segment_time=split_interval,
            interactive=interactive,
        )

    elif chosen_mode in ('2', 'ranges', 'range', 'custom'):
        if interactive:
            console.print(f"\n[bold yellow]Enter time ranges separated by commas (e.g., 0-10, 00:01:00-00:02:00):[/bold yellow]")
            input_str = get_input("Ranges: ")
            time_ranges = parse_time_ranges(input_str, duration)
            if not time_ranges:
                console.print("[bold red]Invalid time ranges provided.[/bold red]")
                return None
        else:
            time_ranges = parse_time_ranges(ranges, duration) if ranges else []
            if not time_ranges:
                return None
            
        tasks = []
        for idx, (start, end) in enumerate(time_ranges, 1):
            out_file = out_directory / f"part_{idx}_{int(start)}-{int(end)}{out_ext}"
            cmd = ["ffmpeg", "-ss", str(start), "-to", str(end), "-i", str(path_obj), "-c", "copy", "-y", "-loglevel", "error", str(out_file)]
            label = f"Part {idx} ({format_seconds(start)} to {format_seconds(end)})"
            tasks.append((idx, label, lambda c=cmd: run_command(c), out_file))
        any_success = _run_split_tasks_parallel(
            tasks,
            interactive=interactive,
            default_error="Failed to generate segment",
        )
            
        if any_success:
            if interactive:
                console.print(f"\n[bold green]Custom split finished! Files are in {out_directory.name}/[/bold green]")
            return out_directory
        return None

    elif chosen_mode in ('3', 'parts', 'n_parts', 'num_parts', 'split_parts'):
        if interactive:
            num_str = get_input("Number of parts: ")
            try:
                parts_count = int(num_str)
                if parts_count < 1:
                    raise ValueError
            except ValueError:
                console.print("[bold red]Invalid input.[/bold red]")
                return None
        else:
            try:
                parts_count = int(num_parts) if num_parts is not None else 2
                if parts_count < 1:
                    return None
            except (ValueError, TypeError):
                return None
            
        split_interval = duration / parts_count
        if interactive and parts_count > 50:
            console.print(f"\n[bold yellow]Found {parts_count} parts to create. Proceed? (y/n)[/bold yellow]")
            choice = get_char("   Choice: ")
            console.print()
            if choice.lower() != 'y':
                console.print("[yellow]Operation cancelled.[/yellow]")
                return None

        if interactive:
            console.print(f"[bold cyan]Splitting into {parts_count} equal parts (~{split_interval:.2f}s each)...[/bold cyan]")

        split_points = [i * split_interval for i in range(1, parts_count)]
        return _run_ffmpeg_segment_split(
            path_obj,
            out_directory,
            out_ext,
            segment_times=split_points,
            interactive=interactive,
        )

    return None

def split_gif(
    path,
    mode="frames",
    frame_format="png",
    interval=None,
    ranges=None,
    num_parts=None,
    output_dir=None,
    interactive=True,
):
    reset_split_diagnostics()
    path_obj = Path(os.path.expanduser(path)).resolve()
    if not path_obj.is_file() or path_obj.suffix.lower() != ".gif":
        if interactive:
            console.print(f"[bold red]Error: Could not find GIF at: [white]{path}[/white][/bold red]")
        return None
    
    duration = get_media_duration(path_obj)
    chosen_mode = str(mode).lower() if mode else "frames"

    if interactive:
        while True:
            console.print(f"\n[bold yellow]Split Options for '{path_obj.name}':[/bold yellow]")
            console.print(" [bold cyan]1.[/bold cyan] Extract Frames (every frame becomes an individual image)")
            console.print(" [bold cyan]2.[/bold cyan] Split into GIF Segments (fixed intervals, custom ranges, or N parts)")
            console.print(" [bold white]B[/bold white]. Back")
            
            user_choice = get_char("\nSelect Option: ")
            console.print()
            if user_choice.lower() == 'b':
                return None
            if user_choice == '1':
                chosen_mode = "frames"
                break
            elif user_choice == '2':
                if duration == 0:
                    console.print("[bold red]Error: Could not determine GIF duration or file is empty.[/bold red]")
                    return None
                console.print(f"\n[bold yellow]GIF Segment Split Options ({format_seconds(duration)}):[/bold yellow]")
                console.print(" [bold cyan]1.[/bold cyan] Fixed Segments (e.g., every 5 seconds)")
                console.print(" [bold cyan]2.[/bold cyan] Custom Range (e.g., 00:00:00-00:01:00)")
                console.print(" [bold cyan]3.[/bold cyan] Split into N parts")
                console.print(" [bold white]B[/bold white]. Back")
                
                sub_choice = get_char("\nSelect Option: ")
                console.print()
                if sub_choice.lower() == 'b':
                    continue
                if sub_choice not in ('1', '2', '3'):
                    console.print(" [dim]Invalid choice[/dim]")
                    time.sleep(0.5)
                    continue
                chosen_mode = sub_choice
                sub_mode = sub_choice
                break
            else:
                console.print(" [dim]Invalid choice[/dim]")
                time.sleep(0.5)
                continue
        
    if output_dir:
        out_directory = Path(os.path.expanduser(str(output_dir)))
    else:
        out_directory = path_obj.parent / f"{path_obj.stem}_split"
    out_directory.mkdir(parents=True, exist_ok=True)
    
    if chosen_mode in ('1', 'frames', 'extract', 'images', 'auto'):
        fmt = frame_format.strip().lower() if frame_format else "png"
        if interactive:
            user_fmt = get_input("Format for frames (PNG/JPG, default: png): ").strip().lower()
            if user_fmt in ["png", "jpg"]:
                fmt = user_fmt
            
        if interactive:
            console.print(f"[bold cyan]Extracting frames to {fmt.upper()}...[/bold cyan]")
        out_pattern = out_directory / f"frame_%03d.{fmt}"
        cmd = ["ffmpeg", "-i", str(path_obj), "-y", "-loglevel", "error", str(out_pattern)]
        with create_progress(console_obj=console, enabled=interactive, show_remaining=False) as progress:
            prog_task = progress.add_task(f"Extracting frames → {fmt.upper()}...", total=None)
            success, error = run_command(cmd)
            if success:
                progress.update(prog_task, total=1, completed=1)
        if success:
            for frame_f in sorted(out_directory.glob(f"frame_*.{fmt}")):
                record_split_generated_file(frame_f)
            if interactive:
                console.print(f"[bold green]Successfully extracted frames to {out_directory.name}/[/bold green]")
            return out_directory
        else:
            record_split_failed_parts([{"part": 1, "error": error or "Failed to extract GIF frames"}])
            if interactive:
                console.print(f"[bold red]FAILED to extract frames[/bold red]")
                if error:
                    console.print(f"   [dim]{error.strip()}[/dim]")
            return None
            
    elif chosen_mode in ('2', '3', 'segments_prompt', 'interval', 'ranges', 'parts', '1'):
        if duration == 0:
            if interactive:
                console.print("[bold red]Error: Could not determine GIF duration or file is empty.[/bold red]")
            return None
            
        sub_mode = chosen_mode
            
        if sub_mode in ('1', 'interval', 'fixed', 'segments_prompt', 'segments'):
            if interactive:
                interval_str = get_input("Interval in seconds (e.g., 5): ")
                try:
                    split_interval = float(interval_str)
                    if split_interval <= 0:
                        raise ValueError
                except ValueError:
                    console.print("[bold red]Invalid interval.[/bold red]")
                    return None
            else:
                try:
                    split_interval = float(interval) if interval is not None else 5.0
                    if split_interval <= 0:
                        split_interval = 5.0
                except (ValueError, TypeError):
                    split_interval = 5.0
                
            num_segments = int(duration // split_interval) + (1 if duration % split_interval > 0 else 0)
            if interactive and num_segments > 50:
                console.print(f"\n[bold yellow]Found {num_segments} segments to create. Proceed? (y/n)[/bold yellow]")
                if get_char("   Choice: ").lower() != 'y':
                    console.print("[yellow]Operation cancelled.[/yellow]")
                    return None

            if interactive:
                console.print(f"[bold cyan]Splitting into segments of {split_interval}s...[/bold cyan]")
            tasks = []
            for i in range(num_segments):
                start = i * split_interval
                out_file = out_directory / f"part_{i+1:03d}.gif"
                cmd = ["ffmpeg", "-ss", str(start), "-t", str(split_interval), "-i", str(path_obj), "-y", "-loglevel", "error", str(out_file)]
                tasks.append((i + 1, f"Part {i+1}", lambda c=cmd: run_command(apply_ffmpeg_thread_limit(c)), out_file))
            any_success = _run_split_tasks_parallel(
                tasks,
                interactive=interactive,
                default_error="Failed to generate segment",
            )
                    
            if any_success:
                if interactive:
                    console.print(f"\n[bold green]Split finished! Files are in {out_directory.name}/[/bold green]")
                return out_directory
            return None

        elif sub_mode in ('2', 'ranges', 'range', 'custom'):
            if interactive:
                console.print(f"\n[bold yellow]Enter time ranges separated by commas (e.g., 0-10, 00:01:00-00:02:00):[/bold yellow]")
                input_str = get_input("Ranges: ")
                time_ranges = parse_time_ranges(input_str, duration)
                if not time_ranges:
                    console.print("[bold red]Invalid time ranges provided.[/bold red]")
                    return None
            else:
                time_ranges = parse_time_ranges(ranges, duration) if ranges else []
                if not time_ranges:
                    return None
                    
            tasks = []
            for idx, (start, end) in enumerate(time_ranges, 1):
                out_file = out_directory / f"part_{idx}_{int(start)}-{int(end)}.gif"
                cmd = ["ffmpeg", "-ss", str(start), "-to", str(end), "-i", str(path_obj), "-y", "-loglevel", "error", str(out_file)]
                label = f"Part {idx} ({format_seconds(start)} to {format_seconds(end)})"
                tasks.append((idx, label, lambda c=cmd: run_command(apply_ffmpeg_thread_limit(c)), out_file))
            any_success = _run_split_tasks_parallel(
                tasks,
                interactive=interactive,
                default_error="Failed to generate segment",
            )
                    
            if any_success:
                if interactive:
                    console.print(f"\n[bold green]Custom split finished! Files are in {out_directory.name}/[/bold green]")
                return out_directory
            return None

        elif sub_mode in ('3', 'parts', 'n_parts', 'split_parts'):
            if interactive:
                num_str = get_input("Number of parts: ")
                try:
                    parts_count = int(num_str)
                    if parts_count < 1:
                        raise ValueError
                except ValueError:
                    console.print("[bold red]Invalid input.[/bold red]")
                    return None
            else:
                try:
                    parts_count = int(num_parts) if num_parts is not None else 2
                    if parts_count < 1:
                        return None
                except (ValueError, TypeError):
                    return None
                    
            split_interval = duration / parts_count
            if interactive and parts_count > 50:
                console.print(f"\n[bold yellow]Found {parts_count} parts to create. Proceed? (y/n)[/bold yellow]")
                if get_char("   Choice: ").lower() != 'y':
                    console.print("[yellow]Operation cancelled.[/yellow]")
                    return None

            if interactive:
                console.print(f"[bold cyan]Splitting into {parts_count} equal parts (~{split_interval:.2f}s each)...[/bold cyan]")
            tasks = []
            for i in range(parts_count):
                start = i * split_interval
                out_file = out_directory / f"part_{i+1:03d}.gif"
                cmd = ["ffmpeg", "-ss", str(start), "-t", str(split_interval), "-i", str(path_obj), "-y", "-loglevel", "error", str(out_file)]
                tasks.append((i + 1, f"Part {i+1}", lambda c=cmd: run_command(apply_ffmpeg_thread_limit(c)), out_file))
            any_success = _run_split_tasks_parallel(
                tasks,
                interactive=interactive,
                default_error="Failed to generate segment",
            )
                    
            if any_success:
                if interactive:
                    console.print(f"\n[bold green]Split finished! Files are in {out_directory.name}/[/bold green]")
                return out_directory
            return None
                
    return None

def split_office(
    path,
    file_type,
    mode="pages",
    ranges=None,
    num_parts=None,
    output_dir=None,
    interactive=True,
):
    reset_split_diagnostics()
    path_obj = Path(os.path.expanduser(path)).resolve()
    if not path_obj.is_file() or path_obj.suffix.lower() != f".{file_type}":
        if interactive:
            console.print(f"[bold red]Error: Could not find {file_type.upper()} at: [white]{path}[/white][/bold red]")
        return None
        
    from modules.doc import convert_office
    
    from customs.file_process import get_convergent_tmp_dir
    tmp_dir = get_convergent_tmp_dir()
    
    unique_id = uuid.uuid4().hex
    temp_office = tmp_dir / f"split_{unique_id}.{file_type}"
    shutil.copy2(path_obj, temp_office)
    temp_pdf = tmp_dir / f"split_{unique_id}.pdf"
    
    try:
        with create_progress(console_obj=console, enabled=interactive, show_remaining=False) as progress:
            prog_task = progress.add_task(f"Converting {path_obj.name} → PDF...", total=None)
            success, err = convert_office(temp_office, "PDF")
            if success:
                progress.update(prog_task, total=1, completed=1)
        if not success:
            if interactive:
                console.print(f"[bold red]Failed to convert to PDF: {err}[/bold red]")
            return None
            
        expected_pdf = temp_office.with_suffix(".pdf")
        if expected_pdf.exists():
            if expected_pdf != temp_pdf:
                shutil.move(str(expected_pdf), str(temp_pdf))
                
        if not temp_pdf.exists():
            if interactive:
                console.print(f"[bold red]Failed to produce PDF for splitting.[/bold red]")
            return None
            
        target_output_dir = Path(os.path.expanduser(str(output_dir))) if output_dir else (path_obj.parent / f"{path_obj.stem}_split")
        
        return split_pdf(
            str(temp_pdf),
            mode=mode,
            ranges=ranges,
            num_parts=num_parts,
            output_dir=target_output_dir,
            interactive=interactive,
            display_name=path_obj.name,
        )
        
    finally:
        try:
            if temp_office.exists():
                temp_office.unlink()
        except:
            pass
        try:
            if temp_pdf.exists():
                temp_pdf.unlink()
        except:
            pass

def split_docx(path, mode="pages", ranges=None, num_parts=None, output_dir=None, interactive=True):
    return split_office(path, "docx", mode=mode, ranges=ranges, num_parts=num_parts, output_dir=output_dir, interactive=interactive)

def split_pptx(path, mode="pages", ranges=None, num_parts=None, output_dir=None, interactive=True):
    return split_office(path, "pptx", mode=mode, ranges=ranges, num_parts=num_parts, output_dir=output_dir, interactive=interactive)
