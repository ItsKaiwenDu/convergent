"""Fast structural PDF engine with automatic fallback.

Provides direct PDF page-count, structural merge, structural split, and
embedded text extraction using the fastest available local backend:
  qpdf / PyMuPDF (fitz) / pikepdf / pypdf
with graceful fallback so callers can always fall back to Ghostscript (`gs`).
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from customs.run_command import is_current_request_cancelled, run_command, which_cached

_UNLOADED = object()
_FITZ_MOD = _UNLOADED
_PIKEPDF_MOD = _UNLOADED
_PYPDF_MOD = _UNLOADED


def _get_fitz():
    global _FITZ_MOD
    if _FITZ_MOD is _UNLOADED:
        try:
            import fitz  # type: ignore
            _FITZ_MOD = fitz
        except Exception:
            _FITZ_MOD = None
    return _FITZ_MOD


def _get_pikepdf():
    global _PIKEPDF_MOD
    if _PIKEPDF_MOD is _UNLOADED:
        try:
            import pikepdf  # type: ignore
            _PIKEPDF_MOD = pikepdf
        except Exception:
            _PIKEPDF_MOD = None
    return _PIKEPDF_MOD


def _get_pypdf():
    global _PYPDF_MOD
    if _PYPDF_MOD is _UNLOADED:
        try:
            import logging
            import pypdf  # type: ignore
            logging.getLogger("pypdf").setLevel(logging.CRITICAL)
            _PYPDF_MOD = pypdf
        except Exception:
            _PYPDF_MOD = None
    return _PYPDF_MOD


def _natural_sort_key(path: Path):
    name = path.name if hasattr(path, "name") else str(path)
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def has_in_process_pdf_library() -> bool:
    """Return True if at least one in-process PDF parser is importable."""
    return bool(_get_fitz() or _get_pikepdf() or _get_pypdf())


def get_pdf_page_count_fast(path, *, allow_subprocess: bool = True) -> int:
    """Return page count of a PDF using fastest available backend.

    Priority: fitz -> pikepdf -> pypdf -> (qpdf if no in-process parser) -> mdls -> gs.
    Returns 0 if page count cannot be determined.
    """
    path_str = str(path)
    tried_in_process = False

    fitz = _get_fitz()
    if fitz is not None:
        tried_in_process = True
        try:
            with fitz.open(path_str) as doc:
                if not getattr(doc, "needs_pass", False):
                    n = len(doc)
                    if n > 0:
                        return n
        except Exception:
            pass

    pikepdf = _get_pikepdf()
    if pikepdf is not None:
        tried_in_process = True
        try:
            with pikepdf.open(path_str) as pdf:
                n = len(pdf.pages)
                if n > 0:
                    return n
        except Exception:
            pass

    pypdf = _get_pypdf()
    if pypdf is not None:
        tried_in_process = True
        try:
            reader = pypdf.PdfReader(path_str)
            if reader.is_encrypted:
                decrypted = False
                try:
                    decrypted = bool(reader.decrypt(""))
                except Exception:
                    decrypted = False
                if not decrypted:
                    raise RuntimeError("Encrypted PDF")
            n = len(reader.pages)
            if n > 0:
                return n
        except Exception:
            pass

    if not allow_subprocess:
        return 0

    try:
        # Only invoke qpdf subprocess when no in-process Python PDF library was available
        # (if an in-process parser already tried and rejected corrupt/dummy bytes, skip
        # straight to mdls/gs which also preserves lenient gs fallback).
        if not tried_in_process and which_cached("qpdf", shutil.which):
            try:
                res = subprocess.run(
                    ["qpdf", "--show-npages", path_str],
                    capture_output=True,
                    stdin=subprocess.DEVNULL,
                    text=True,
                )
                if res.returncode == 0 and res.stdout.strip().isdigit():
                    n = int(res.stdout.strip())
                    if n > 0:
                        return n
            except FileNotFoundError:
                pass

        if which_cached("mdls", shutil.which):
            try:
                result = subprocess.run(
                    ["mdls", "-name", "kMDItemNumberOfPages", "-raw", path_str],
                    capture_output=True,
                    text=True,
                )
                if (
                    result.returncode == 0
                    and result.stdout.strip()
                    and result.stdout.strip() != "(null)"
                ):
                    return int(result.stdout.strip())
            except FileNotFoundError:
                pass

        if which_cached("gs", shutil.which):
            resolved_p = Path(path_str).resolve()
            cmd = [
                "gs",
                "-q",
                "-dNODISPLAY",
                "-dSAFER",
                f"--permit-file-read={resolved_p}",
                "-c",
                f"({resolved_p}) (r) file runpdfbegin pdfpagecount = quit",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                return int(result.stdout.strip())
    except Exception:
        pass
    return 0


def _cleanup_partial(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass


def merge_pdfs_fast(pdf_files: Sequence[Path], dest_path: Path) -> Tuple[bool, str]:
    """Structurally merge PDFs without re-rendering streams.

    Priority: qpdf -> fitz -> pikepdf -> pypdf.
    Returns (True, "") on success, or (False, reason) so callers can fall back to `gs`.
    """
    files = [Path(f) for f in pdf_files]
    dest = Path(dest_path)
    if not files:
        return False, "No PDF files provided"

    last_err = ""

    # 1. qpdf CLI (C++ structural merge, fastest for large PDFs)
    if which_cached("qpdf", shutil.which):
        cmd = ["qpdf", "--empty", "--pages"] + [str(f) for f in files] + ["--", str(dest)]
        ok, err = run_command(cmd)
        if ok and dest.exists() and dest.stat().st_size > 0:
            return True, ""
        _cleanup_partial(dest)
        if err:
            last_err = err

    # 2. PyMuPDF (fitz)
    fitz = _get_fitz()
    if fitz is not None:
        try:
            out_doc = fitz.open()
            try:
                for f in files:
                    with fitz.open(str(f)) as src_doc:
                        if getattr(src_doc, "needs_pass", False):
                            raise RuntimeError(f"Encrypted PDF: {f.name}")
                        if len(src_doc) == 0:
                            raise RuntimeError(f"Empty PDF: {f.name}")
                        out_doc.insert_pdf(src_doc)
                if len(out_doc) == 0:
                    raise RuntimeError("No pages merged")
                out_doc.save(str(dest), garbage=3, deflate=True)
            finally:
                out_doc.close()
            if dest.exists() and dest.stat().st_size > 0:
                return True, ""
        except Exception as exc:
            last_err = str(exc)
            _cleanup_partial(dest)

    # 3. pikepdf (libqpdf C++ bindings)
    pikepdf = _get_pikepdf()
    if pikepdf is not None:
        try:
            out_pdf = pikepdf.Pdf.new()
            try:
                for f in files:
                    with pikepdf.open(str(f)) as src_pdf:
                        if len(src_pdf.pages) == 0:
                            raise RuntimeError(f"Empty PDF: {f.name}")
                        out_pdf.pages.extend(src_pdf.pages)
                if len(out_pdf.pages) == 0:
                    raise RuntimeError("No pages merged")
                out_pdf.save(str(dest))
            finally:
                out_pdf.close()
            if dest.exists() and dest.stat().st_size > 0:
                return True, ""
        except Exception as exc:
            last_err = str(exc)
            _cleanup_partial(dest)

    # 4. pypdf (pure Python structural merge, already installed)
    pypdf = _get_pypdf()
    if pypdf is not None:
        try:
            writer = pypdf.PdfWriter()
            total_pages = 0
            for f in files:
                reader = pypdf.PdfReader(str(f))
                if reader.is_encrypted:
                    if not reader.decrypt(""):
                        raise RuntimeError(f"Encrypted PDF: {f.name}")
                if len(reader.pages) == 0:
                    raise RuntimeError(f"Empty PDF: {f.name}")
                writer.append(reader)
                total_pages += len(reader.pages)
            if total_pages == 0:
                raise RuntimeError("No pages merged")
            with open(dest, "wb") as fh:
                writer.write(fh)
            if dest.exists() and dest.stat().st_size > 0:
                return True, ""
        except Exception as exc:
            last_err = str(exc)
            _cleanup_partial(dest)

    return False, last_err


def _clear_dir_pdfs(directory: Path) -> None:
    for p in directory.glob("*.pdf"):
        _cleanup_partial(p)


def split_pdf_pages_fast(source: Path, staging_dir: Path) -> Tuple[bool, List[Path], str]:
    """Split every page of `source` into `staging_dir/page_%03d.pdf` structurally.

    Priority: qpdf -> fitz -> pikepdf -> pypdf.
    Returns (success, sorted_page_paths, error_message).
    """
    src = Path(source)
    staging = Path(staging_dir)
    last_err = ""

    if is_current_request_cancelled():
        return False, [], "Operation cancelled."

    # 1. qpdf --split-pages
    if which_cached("qpdf", shutil.which):
        raw_out = staging / "qpdf_page.pdf"
        ok, err = run_command(["qpdf", "--split-pages", str(src), str(raw_out)])
        if is_current_request_cancelled():
            _clear_dir_pdfs(staging)
            return False, [], "Operation cancelled."
        if ok:
            produced = sorted(staging.glob("qpdf_page-*.pdf"), key=_natural_sort_key)
            if produced:
                normalized: List[Path] = []
                for idx, pf in enumerate(produced, 1):
                    target = staging / f"page_{idx:03d}.pdf"
                    os.replace(str(pf), str(target))
                    normalized.append(target)
                return True, normalized, ""
        _clear_dir_pdfs(staging)
        if err:
            last_err = err

    # 2. PyMuPDF (fitz)
    fitz = _get_fitz()
    if fitz is not None:
        try:
            with fitz.open(str(src)) as doc:
                if getattr(doc, "needs_pass", False):
                    raise RuntimeError("Encrypted PDF")
                n = len(doc)
                if n == 0:
                    raise RuntimeError("Empty PDF")
                produced: List[Path] = []
                for i in range(n):
                    if is_current_request_cancelled():
                        _clear_dir_pdfs(staging)
                        return False, [], "Operation cancelled."
                    out_p = staging / f"page_{i + 1:03d}.pdf"
                    single = fitz.open()
                    try:
                        single.insert_pdf(doc, from_page=i, to_page=i)
                        single.save(str(out_p), garbage=3, deflate=True)
                    finally:
                        single.close()
                    produced.append(out_p)
                return True, produced, ""
        except Exception as exc:
            last_err = str(exc)
            _clear_dir_pdfs(staging)

    # 3. pikepdf
    pikepdf = _get_pikepdf()
    if pikepdf is not None:
        try:
            with pikepdf.open(str(src)) as pdf:
                n = len(pdf.pages)
                if n == 0:
                    raise RuntimeError("Empty PDF")
                produced = []
                for i in range(n):
                    if is_current_request_cancelled():
                        _clear_dir_pdfs(staging)
                        return False, [], "Operation cancelled."
                    out_p = staging / f"page_{i + 1:03d}.pdf"
                    single = pikepdf.Pdf.new()
                    try:
                        single.pages.append(pdf.pages[i])
                        single.save(str(out_p))
                    finally:
                        single.close()
                    produced.append(out_p)
                return True, produced, ""
        except Exception as exc:
            last_err = str(exc)
            _clear_dir_pdfs(staging)

    # 4. pypdf (opens PDF once and extracts all pages in-process)
    pypdf = _get_pypdf()
    if pypdf is not None:
        try:
            reader = pypdf.PdfReader(str(src))
            if reader.is_encrypted:
                if not reader.decrypt(""):
                    raise RuntimeError("Encrypted PDF")
            n = len(reader.pages)
            if n == 0:
                raise RuntimeError("Empty PDF")
            produced = []
            for i in range(n):
                if is_current_request_cancelled():
                    _clear_dir_pdfs(staging)
                    return False, [], "Operation cancelled."
                out_p = staging / f"page_{i + 1:03d}.pdf"
                writer = pypdf.PdfWriter()
                writer.add_page(reader.pages[i])
                with open(out_p, "wb") as fh:
                    writer.write(fh)
                produced.append(out_p)
            return True, produced, ""
        except Exception as exc:
            last_err = str(exc)
            _clear_dir_pdfs(staging)

    return False, [], last_err


def split_pdf_ranges_fast(
    source: Path,
    range_specs: Sequence[Tuple[int, int, int, Path]],
) -> Tuple[bool, List[Tuple[int, Path, bool, str]]]:
    """Structurally extract page ranges from `source`.

    `range_specs`: sequence of `(part_idx, start_page, end_page, out_file)` (1-indexed inclusive).
    Priority: qpdf (parallel) -> fitz -> pikepdf -> pypdf.

    Returns `(handled, results)` where `results` is a list of
    `(part_idx, out_file, ok, err)` in exact `range_specs` order.
    If `handled` is False, no fast backend could process the PDF and the caller
    should fall back to Ghostscript (`gs`).
    """
    src = Path(source)
    specs = list(range_specs)
    if not specs:
        return False, []
    if is_current_request_cancelled():
        return True, []

    # 1. qpdf CLI (parallel across ranges)
    if which_cached("qpdf", shutil.which):
        def _run_qpdf_one(spec):
            part_idx, start, end, out_file = spec
            if is_current_request_cancelled():
                return part_idx, out_file, False, "Operation cancelled.", True
            tmp_out = out_file.parent / f".tmp_{uuid.uuid4().hex[:8]}_{out_file.name}"
            cmd = ["qpdf", str(src), "--pages", ".", f"{start}-{end}", "--", str(tmp_out)]
            ok, err = run_command(cmd)
            if ok and tmp_out.exists() and tmp_out.stat().st_size > 0:
                os.replace(str(tmp_out), str(out_file))
                return part_idx, out_file, True, "", False
            _cleanup_partial(tmp_out)
            return part_idx, out_file, False, err or "qpdf range split failed", False

        if len(specs) == 1:
            r0 = _run_qpdf_one(specs[0])
            raw_results = [r0]
        else:
            workers = min(len(specs), os.cpu_count() or 4, 8)
            by_pos: Dict[int, tuple] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                fut_map = {}
                for pos, spec in enumerate(specs):
                    if is_current_request_cancelled():
                        break
                    ctx = contextvars.copy_context()
                    fut_map[executor.submit(ctx.run, _run_qpdf_one, spec)] = pos
                for fut in concurrent.futures.as_completed(fut_map):
                    pos = fut_map[fut]
                    try:
                        by_pos[pos] = fut.result()
                    except Exception as exc:
                        p_idx, _, _, out_f = specs[pos]
                        by_pos[pos] = (p_idx, out_f, False, str(exc), False)
                    if is_current_request_cancelled():
                        for rem in fut_map:
                            rem.cancel()
            raw_results = [by_pos[pos] for pos in range(len(specs)) if pos in by_pos]

        if is_current_request_cancelled():
            return True, [(p, f, ok, err) for (p, f, ok, err, canc) in raw_results if not canc]
        if any(ok for (_, _, ok, _, _) in raw_results):
            return True, [(p, f, ok, err) for (p, f, ok, err, canc) in raw_results if not canc]

    # 2. PyMuPDF (fitz) - open once
    fitz = _get_fitz()
    if fitz is not None:
        try:
            with fitz.open(str(src)) as doc:
                if getattr(doc, "needs_pass", False) or len(doc) == 0:
                    raise RuntimeError("Unreadable PDF")
                n = len(doc)
                results: List[Tuple[int, Path, bool, str]] = []
                for part_idx, start, end, out_file in specs:
                    if is_current_request_cancelled():
                        break
                    if start < 1 or end > n or start > end:
                        results.append((part_idx, out_file, False, f"Page range {start}-{end} out of bounds"))
                        continue
                    tmp_out = out_file.parent / f".tmp_{uuid.uuid4().hex[:8]}_{out_file.name}"
                    try:
                        sub = fitz.open()
                        try:
                            sub.insert_pdf(doc, from_page=start - 1, to_page=end - 1)
                            sub.save(str(tmp_out), garbage=3, deflate=True)
                        finally:
                            sub.close()
                        os.replace(str(tmp_out), str(out_file))
                        results.append((part_idx, out_file, True, ""))
                    except Exception as exc:
                        _cleanup_partial(tmp_out)
                        results.append((part_idx, out_file, False, str(exc)))
                return True, results
        except Exception:
            pass

    # 3. pikepdf - open once
    pikepdf = _get_pikepdf()
    if pikepdf is not None:
        try:
            with pikepdf.open(str(src)) as pdf:
                n = len(pdf.pages)
                if n == 0:
                    raise RuntimeError("Empty PDF")
                results = []
                for part_idx, start, end, out_file in specs:
                    if is_current_request_cancelled():
                        break
                    if start < 1 or end > n or start > end:
                        results.append((part_idx, out_file, False, f"Page range {start}-{end} out of bounds"))
                        continue
                    tmp_out = out_file.parent / f".tmp_{uuid.uuid4().hex[:8]}_{out_file.name}"
                    try:
                        sub = pikepdf.Pdf.new()
                        try:
                            for p_idx in range(start - 1, end):
                                sub.pages.append(pdf.pages[p_idx])
                            sub.save(str(tmp_out))
                        finally:
                            sub.close()
                        os.replace(str(tmp_out), str(out_file))
                        results.append((part_idx, out_file, True, ""))
                    except Exception as exc:
                        _cleanup_partial(tmp_out)
                        results.append((part_idx, out_file, False, str(exc)))
                return True, results
        except Exception:
            pass

    # 4. pypdf - open once
    pypdf = _get_pypdf()
    if pypdf is not None:
        try:
            reader = pypdf.PdfReader(str(src))
            if reader.is_encrypted:
                if not reader.decrypt(""):
                    raise RuntimeError("Encrypted PDF")
            n = len(reader.pages)
            if n == 0:
                raise RuntimeError("Empty PDF")
            results = []
            for part_idx, start, end, out_file in specs:
                if is_current_request_cancelled():
                    break
                if start < 1 or end > n or start > end:
                    results.append((part_idx, out_file, False, f"Page range {start}-{end} out of bounds"))
                    continue
                tmp_out = out_file.parent / f".tmp_{uuid.uuid4().hex[:8]}_{out_file.name}"
                try:
                    writer = pypdf.PdfWriter()
                    for p_idx in range(start - 1, end):
                        writer.add_page(reader.pages[p_idx])
                    with open(tmp_out, "wb") as fh:
                        writer.write(fh)
                    os.replace(str(tmp_out), str(out_file))
                    results.append((part_idx, out_file, True, ""))
                except Exception as exc:
                    _cleanup_partial(tmp_out)
                    results.append((part_idx, out_file, False, str(exc)))
            return True, results
        except Exception:
            pass

    return False, []


def partition_page_ranges(total_pages: int, num_chunks: int) -> List[Tuple[int, int]]:
    """Partition 1..total_pages into up to `num_chunks` balanced (start, end) 1-indexed inclusive ranges."""
    if total_pages <= 0 or num_chunks <= 0:
        return []
    chunks = min(total_pages, num_chunks)
    base = total_pages // chunks
    rem = total_pages % chunks
    out: List[Tuple[int, int]] = []
    cur = 1
    for i in range(chunks):
        size = base + (1 if i < rem else 0)
        end = cur + size - 1
        out.append((cur, end))
        cur = end + 1
    return out
