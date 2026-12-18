import concurrent.futures
import contextvars
import os
import re
import uuid
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
from customs.run_command import is_current_request_cancelled, run_command, send_to_trash, which_cached
from modules import pdf_engine

def required_dependencies(source_format, target_format, **options):
    return ["ghostscript"]


def _natural_sort_key(path: Path):
    name = path.name if hasattr(path, "name") else str(path)
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _force_remove_staging(staging_path: Path):
    if not staging_path.exists():
        return
    for root, dirs, files in os.walk(staging_path, topdown=False):
        for f in files:
            fp = Path(root) / f
            try:
                if hasattr(os, "chflags"):
                    try:
                        os.chflags(fp, 0)
                    except Exception:
                        pass
                fp.chmod(0o777)
                fp.unlink(missing_ok=True)
            except Exception:
                pass
        for d in dirs:
            dp = Path(root) / d
            try:
                if hasattr(os, "chflags"):
                    try:
                        os.chflags(dp, 0)
                    except Exception:
                        pass
                dp.chmod(0o777)
                dp.rmdir()
            except Exception:
                pass
    try:
        if hasattr(os, "chflags"):
            try:
                os.chflags(staging_path, 0)
            except Exception:
                pass
        staging_path.chmod(0o777)
        staging_path.rmdir()
    except Exception:
        pass


def _clear_staging_contents(staging_dir: Path) -> None:
    for item in list(staging_dir.iterdir()):
        if item.is_dir():
            _force_remove_staging(item)
        else:
            try:
                item.unlink(missing_ok=True)
            except Exception:
                pass


def _render_pdf_with_fitz(
    resolved_src: Path,
    staging_dir: Path,
    target_ext: str,
    dpi_val: int,
    total_pages: int,
) -> Tuple[bool, str]:
    """Render PDF pages in parallel using PyMuPDF (fitz)."""
    fitz = pdf_engine._get_fitz()
    if fitz is None:
        return False, ""

    pil_image = None
    if target_ext in ("tif", "bmp"):
        try:
            from PIL import Image  # type: ignore
            pil_image = Image
        except Exception:
            return False, "Pillow unavailable for PyMuPDF tif/bmp save"
    elif target_ext not in ("png", "jpg"):
        return False, f"Unsupported PyMuPDF target {target_ext}"

    try:
        with fitz.open(str(resolved_src)) as doc:
            if getattr(doc, "needs_pass", False):
                return False, "Encrypted PDF"
            page_count = len(doc)
            if page_count <= 0:
                return False, "Empty PDF"
    except Exception as exc:
        return False, str(exc)

    zoom = dpi_val / 72.0
    workers = min(os.cpu_count() or 4, page_count, 8)
    ranges = pdf_engine.partition_page_ranges(page_count, workers)

    def _render_chunk(start_page: int, end_page: int) -> Tuple[bool, str]:
        try:
            mat = fitz.Matrix(zoom, zoom)
            with fitz.open(str(resolved_src)) as doc:
                for pno in range(start_page, end_page + 1):
                    if is_current_request_cancelled():
                        return False, "Operation cancelled."
                    page = doc.load_page(pno - 1)
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    out_file = staging_dir / f"page_{pno:03d}.{target_ext}"
                    if target_ext in ("png", "jpg"):
                        pix.save(str(out_file))
                    else:
                        mode = "RGB" if pix.n < 4 else "RGBA"
                        img = pil_image.frombytes(mode, [pix.width, pix.height], pix.samples)
                        fmt = "TIFF" if target_ext == "tif" else "BMP"
                        img.save(str(out_file), format=fmt)
            return True, ""
        except Exception as exc:
            return False, str(exc)

    if len(ranges) == 1:
        ok, err = _render_chunk(*ranges[0])
        if ok:
            return True, ""
        _clear_staging_contents(staging_dir)
        return False, err

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as executor:
        futs = []
        for s, e in ranges:
            ctx = contextvars.copy_context()
            futs.append(executor.submit(ctx.run, _render_chunk, s, e))
        for fut in futs:
            ok, err = fut.result()
            if not ok:
                _clear_staging_contents(staging_dir)
                return False, err

    return True, ""


def _assemble_chunks(chunk_files_lists: List[List[Path]], staging_dir: Path, target_ext: str) -> List[Path]:
    """Move chunked output files sequentially into staging_dir/page_%03d.<ext>."""
    assembled: List[Path] = []
    idx = 1
    for files in chunk_files_lists:
        for f in files:
            dest = staging_dir / f"page_{idx:03d}.{target_ext}"
            os.replace(str(f), str(dest))
            assembled.append(dest)
            idx += 1
    return assembled


def _render_pdf_with_mutool(
    resolved_src: Path,
    staging_dir: Path,
    target_ext: str,
    dpi_val: int,
    total_pages: int,
) -> Tuple[bool, str]:
    """Render PDF pages using MuPDF's `mutool draw` (parallelized when >= 4 pages)."""
    if target_ext != "png" or not which_cached("mutool", shutil.which):
        return False, ""

    if total_pages >= 4:
        workers = min(4, os.cpu_count() or 4, total_pages)
        ranges = pdf_engine.partition_page_ranges(total_pages, workers)
        chunk_dirs = []
        for k in range(len(ranges)):
            cd = staging_dir / f"mutool_chunk_{k}"
            cd.mkdir(parents=True, exist_ok=True)
            chunk_dirs.append(cd)

        def _run_chunk(idx_range):
            k, (s, e) = idx_range
            if is_current_request_cancelled():
                return k, False, "Operation cancelled.", []
            cd = chunk_dirs[k]
            out_pat = cd / f"page_%03d.{target_ext}"
            cmd = ["mutool", "draw", "-q", "-r", str(dpi_val), "-o", str(out_pat), str(resolved_src), f"{s}-{e}"]
            ok, err = run_command(cmd)
            files = sorted(cd.glob(f"page_*.{target_ext}"), key=_natural_sort_key) if ok else []
            return k, bool(ok and files), err, files

        by_k = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as executor:
            futs = [executor.submit(contextvars.copy_context().run, _run_chunk, item) for item in enumerate(ranges)]
            for fut in futs:
                k, ok, err, files = fut.result()
                by_k[k] = (ok, err, files)

        if all(by_k[k][0] for k in range(len(ranges))):
            _assemble_chunks([by_k[k][2] for k in range(len(ranges))], staging_dir, target_ext)
            for cd in chunk_dirs:
                _force_remove_staging(cd)
            return True, ""

        last_err = next((by_k[k][1] for k in range(len(ranges)) if not by_k[k][0] and by_k[k][1]), "")
        _clear_staging_contents(staging_dir)
        return False, last_err

    out_pat = staging_dir / f"page_%03d.{target_ext}"
    ok, err = run_command(["mutool", "draw", "-q", "-r", str(dpi_val), "-o", str(out_pat), str(resolved_src)])
    if ok and list(staging_dir.glob(f"page_*.{target_ext}")):
        return True, ""
    _clear_staging_contents(staging_dir)
    return False, err


def _render_pdf_with_pdftoppm(
    resolved_src: Path,
    staging_dir: Path,
    target_ext: str,
    dpi_val: int,
    total_pages: int,
) -> Tuple[bool, str]:
    """Render PDF pages using Poppler's `pdftoppm` (parallelized when >= 4 pages)."""
    fmt_flags = {"png": "-png", "jpg": "-jpeg", "tif": "-tiff"}
    fmt_flag = fmt_flags.get(target_ext)
    if not fmt_flag or not which_cached("pdftoppm", shutil.which):
        return False, ""

    def _glob_pdftoppm(directory: Path, prefix: str) -> List[Path]:
        # pdftoppm uses .jpg for -jpeg, .png for -png, .tif for -tiff
        candidates = [p for p in directory.glob(f"{prefix}-*.*") if p.is_file()]
        return sorted(candidates, key=_natural_sort_key)

    if total_pages >= 4:
        workers = min(4, os.cpu_count() or 4, total_pages)
        ranges = pdf_engine.partition_page_ranges(total_pages, workers)
        chunk_dirs = []
        for k in range(len(ranges)):
            cd = staging_dir / f"ppm_chunk_{k}"
            cd.mkdir(parents=True, exist_ok=True)
            chunk_dirs.append(cd)

        def _run_chunk(idx_range):
            k, (s, e) = idx_range
            if is_current_request_cancelled():
                return k, False, "Operation cancelled.", []
            cd = chunk_dirs[k]
            prefix = cd / "raw"
            cmd = ["pdftoppm", fmt_flag, "-r", str(dpi_val), "-f", str(s), "-l", str(e), str(resolved_src), str(prefix)]
            ok, err = run_command(cmd)
            files = _glob_pdftoppm(cd, "raw") if ok else []
            return k, bool(ok and files), err, files

        by_k = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as executor:
            futs = [executor.submit(contextvars.copy_context().run, _run_chunk, item) for item in enumerate(ranges)]
            for fut in futs:
                k, ok, err, files = fut.result()
                by_k[k] = (ok, err, files)

        if all(by_k[k][0] for k in range(len(ranges))):
            _assemble_chunks([by_k[k][2] for k in range(len(ranges))], staging_dir, target_ext)
            for cd in chunk_dirs:
                _force_remove_staging(cd)
            return True, ""

        last_err = next((by_k[k][1] for k in range(len(ranges)) if not by_k[k][0] and by_k[k][1]), "")
        _clear_staging_contents(staging_dir)
        return False, last_err

    raw_dir = staging_dir / "ppm_single"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ok, err = run_command(["pdftoppm", fmt_flag, "-r", str(dpi_val), str(resolved_src), str(raw_dir / "raw")])
    files = _glob_pdftoppm(raw_dir, "raw") if ok else []
    if ok and files:
        _assemble_chunks([files], staging_dir, target_ext)
        _force_remove_staging(raw_dir)
        return True, ""
    _clear_staging_contents(staging_dir)
    return False, err


def _render_pdf_with_parallel_gs(
    resolved_src: Path,
    staging_dir: Path,
    target_ext: str,
    device: str,
    dpi_val: int,
    total_pages: int,
) -> Tuple[bool, str]:
    """Split large PDFs (>= 8 pages) across parallel Ghostscript workers."""
    workers = min(4, os.cpu_count() or 4, total_pages)
    ranges = pdf_engine.partition_page_ranges(total_pages, workers)
    if len(ranges) <= 1:
        return False, ""

    chunk_dirs = []
    for k in range(len(ranges)):
        cd = (staging_dir / f"gs_chunk_{k}").resolve()
        cd.mkdir(parents=True, exist_ok=True)
        chunk_dirs.append(cd)

    def _run_chunk(idx_range):
        k, (s, e) = idx_range
        if is_current_request_cancelled():
            return k, False, "Operation cancelled.", []
        cd = chunk_dirs[k]
        out_pat = cd / f"page_%03d.{target_ext}"
        cmd = [
            "gs",
            "-dNOPAUSE",
            "-dBATCH",
            "-dSAFER",
            f"--permit-file-read={resolved_src}",
            f"--permit-file-write={cd}/*",
            "-sDEVICE=" + device,
            f"-r{dpi_val}",
            f"-dFirstPage={s}",
            f"-dLastPage={e}",
            f"-sOUTPUTFILE={out_pat}",
            str(resolved_src),
        ]
        ok, err = run_command(cmd)
        files = sorted(cd.glob(f"page_*.{target_ext}"), key=_natural_sort_key) if ok else []
        return k, bool(ok and files), err, files

    by_k = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as executor:
        futs = [executor.submit(contextvars.copy_context().run, _run_chunk, item) for item in enumerate(ranges)]
        for fut in futs:
            k, ok, err, files = fut.result()
            by_k[k] = (ok, err, files)

    if all(by_k[k][0] for k in range(len(ranges))):
        _assemble_chunks([by_k[k][2] for k in range(len(ranges))], staging_dir, target_ext)
        for cd in chunk_dirs:
            _force_remove_staging(cd)
        return True, ""

    last_err = next((by_k[k][1] for k in range(len(ranges)) if not by_k[k][0] and by_k[k][1]), "")
    _clear_staging_contents(staging_dir)
    return False, last_err


def convert_pdf_to_image(source, target_ext, dpi=300, output_dir=None):
    path_obj = Path(os.path.expanduser(source))
    if not path_obj.is_file() or path_obj.suffix.lower() != ".pdf":
        return False, f"Not a valid PDF file: {source}"

    if output_dir:
        dest_p = Path(os.path.expanduser(str(output_dir)))
        if dest_p.name == f"{path_obj.stem}_images":
            output_dir = dest_p
        else:
            output_dir = dest_p / f"{path_obj.stem}_images"
    else:
        output_dir = path_obj.parent / f"{path_obj.stem}_images"
        send_to_trash(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    target_ext = target_ext.lower()
    staging_dir = (output_dir / f".tmp_staging_{uuid.uuid4().hex[:8]}").resolve()
    staging_dir.mkdir(parents=True, exist_ok=True)

    device = "jpeg" if target_ext == "jpg" else "tiff24nc" if target_ext == "tif" else "bmp16m" if target_ext == "bmp" else "png16m"
    dpi_val = int(dpi) if dpi is not None and int(dpi) > 0 else 300
    resolved_src = path_obj.resolve()

    try:
        # Fast in-process page count (zero subprocesses); returns 0 for corrupt/dummy test PDFs
        total_pages = pdf_engine.get_pdf_page_count_fast(resolved_src, allow_subprocess=False)
        try_fast_renderers = total_pages > 0 or (
            not pdf_engine.has_in_process_pdf_library() and resolved_src.stat().st_size >= 64
        )

        success = False
        error = ""

        # 1. PyMuPDF (fitz) parallel in-process rendering
        if try_fast_renderers and not success and not is_current_request_cancelled():
            ok_fitz, err_fitz = _render_pdf_with_fitz(resolved_src, staging_dir, target_ext, dpi_val, total_pages)
            if ok_fitz:
                success = True
            elif err_fitz:
                error = err_fitz

        # 2. MuPDF CLI (`mutool draw`, parallel when >= 4 pages)
        if try_fast_renderers and not success and not is_current_request_cancelled():
            ok_mutool, err_mutool = _render_pdf_with_mutool(resolved_src, staging_dir, target_ext, dpi_val, total_pages)
            if ok_mutool:
                success = True
            elif err_mutool:
                error = err_mutool

        # 3. Poppler (`pdftoppm`, parallel when >= 4 pages)
        if try_fast_renderers and not success and not is_current_request_cancelled():
            ok_ppm, err_ppm = _render_pdf_with_pdftoppm(resolved_src, staging_dir, target_ext, dpi_val, total_pages)
            if ok_ppm:
                success = True
            elif err_ppm:
                error = err_ppm

        # 4. Parallel Ghostscript (`gs`) for larger PDFs (>= 8 pages)
        if not success and total_pages >= 8 and not is_current_request_cancelled():
            ok_pgs, err_pgs = _render_pdf_with_parallel_gs(resolved_src, staging_dir, target_ext, device, dpi_val, total_pages)
            if ok_pgs:
                success = True
            elif err_pgs:
                error = err_pgs

        # 5. Single-process Ghostscript fallback (small PDFs, unknown page counts, or fallback)
        if not success and not is_current_request_cancelled():
            output_pattern = staging_dir / f"page_%03d.{target_ext}"
            cmd = [
                "gs",
                "-dNOPAUSE",
                "-dBATCH",
                "-dSAFER",
                f"--permit-file-read={resolved_src}",
                f"--permit-file-write={staging_dir}/*",
                "-sDEVICE=" + device,
                f"-r{dpi_val}",
                f"-sOUTPUTFILE={output_pattern}",
                str(resolved_src),
            ]
            success, error = run_command(cmd)

        if is_current_request_cancelled():
            return False, "Operation cancelled."

        if success:
            new_pages = sorted(list(staging_dir.glob(f"page_*.{target_ext}")), key=_natural_sort_key)
            if new_pages:
                # Pre-validate all target destinations before deleting or moving anything
                for p in new_pages:
                    target_p = output_dir / p.name
                    if target_p.is_dir() or target_p.is_symlink():
                        return False, f"Destination conflict: '{target_p}' is an existing directory or symlink."

                # Staging backup of existing page files for rollback protection
                old_pages = [f for f in output_dir.glob(f"page_*.{target_ext}") if f.is_file()]
                backup_dir = staging_dir / "old_backup"
                backup_dir.mkdir(parents=True, exist_ok=True)
                moved_to_backup = []
                try:
                    for old_f in old_pages:
                        bak_p = backup_dir / old_f.name
                        os.replace(str(old_f), str(bak_p))
                        moved_to_backup.append((old_f, bak_p))
                except Exception as e:
                    # Rollback moving to backup
                    for orig_p, bak_p in moved_to_backup:
                        if bak_p.exists():
                            try:
                                os.replace(str(bak_p), str(orig_p))
                            except Exception:
                                pass
                    return False, f"Failed to prepare destination page updates: {e}"

                # Move new pages into place
                moved_new = []
                try:
                    for p in new_pages:
                        target_p = output_dir / p.name
                        os.replace(str(p), str(target_p))
                        moved_new.append(target_p)
                except Exception as e:
                    # Rollback: remove partially placed new pages and restore original old pages
                    for np in moved_new:
                        if np.exists():
                            try:
                                np.unlink()
                            except Exception:
                                pass
                    for orig_p, bak_p in moved_to_backup:
                        if bak_p.exists():
                            try:
                                os.replace(str(bak_p), str(orig_p))
                            except Exception:
                                pass
                    return False, f"Failed to publish new pages: {e}"
                return True, ""
            return False, error or "Ghostscript generated no page images (document may be empty, encrypted, or corrupted)."
        return False, error
    finally:
        _force_remove_staging(staging_dir)
