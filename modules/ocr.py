import concurrent.futures
import contextvars
import importlib.util
import os
import re
import sys
import subprocess
import shutil
import tempfile
import threading
from pathlib import Path
from customs.run_command import (
    CURRENT_CHILD_THREADS,
    LAST_COMMAND_STDERR,
    LAST_COMMAND_STDOUT,
    compute_child_thread_limit,
    get_last_command_stderr,
    get_last_command_stdout,
    is_current_request_cancelled,
    run_command,
    run_command_output,
    which_cached,
)
from modules import macos_vision, pdf_engine

# Prefer zero-dependency ctypes Vision bridge on macOS, falling back to PyObjC
# if installed. Keep HAS_MACOS_VISION as a plain bool compatible with
# unittest.mock.patch("modules.ocr.HAS_MACOS_VISION", ...).
HAS_MACOS_VISION = (
    sys.platform == "darwin"
    and (
        macos_vision.is_available()
        or (
            importlib.util.find_spec("objc") is not None
            and importlib.util.find_spec("Foundation") is not None
            and importlib.util.find_spec("Vision") is not None
        )
    )
)

_VISION_LOCK = threading.Lock()
_VISION_MODULES = None


def _load_macos_vision():
    global _VISION_MODULES
    if _VISION_MODULES is not None:
        return _VISION_MODULES
    with _VISION_LOCK:
        if _VISION_MODULES is not None:
            return _VISION_MODULES
        import objc  # type: ignore
        from Foundation import NSURL  # type: ignore
        from Vision import VNImageRequestHandler, VNRecognizeTextRequest  # type: ignore
        _VISION_MODULES = (objc, NSURL, VNImageRequestHandler, VNRecognizeTextRequest)
        return _VISION_MODULES


def required_dependencies(source_format, target_format, **options):
    tools = [] if HAS_MACOS_VISION else ["tesseract"]
    if source_format == "PDF":
        if not any(which_cached(cmd, shutil.which) for cmd in ("pdftoppm", "gs")):
            tools.append("ghostscript")
    elif not HAS_MACOS_VISION and source_format not in ("PNG", "JPG", "JPEG", "WEBP"):
        if not any(which_cached(cmd, shutil.which) for cmd in ("sips", "magick", "convert", "ffmpeg")):
            tools.append("imagemagick")
    if target_format == "DOCX":
        tools.append("pandoc")
    return tools


def _convert_image_to_temp_png(source: Path) -> Path:
    """
    Converts an image file (HEIC, HEIF, WEBP, etc.) to a temporary PNG for OCR processing.
    Uses sips (macOS-native) with ImageMagick or FFmpeg as fallback.
    Returns Path of temporary PNG file (caller must delete it).
    """
    fd, tmp_png_path = tempfile.mkstemp(suffix="_ocr_tmp.png")
    os.close(fd)
    tmp_png = Path(tmp_png_path)
    
    # Try sips first (macOS native, zero dependencies)
    if which_cached("sips", shutil.which):
        result = subprocess.run(
            ["sips", "-s", "format", "png", str(source), "--out", str(tmp_png)],
            capture_output=True, text=True
        )
        if result.returncode == 0 and tmp_png.exists():
            return tmp_png
    
    # Fallback: ImageMagick
    if which_cached("magick", shutil.which):
        result = subprocess.run(
            ["magick", str(source), str(tmp_png)],
            capture_output=True, text=True
        )
        if result.returncode == 0 and tmp_png.exists():
            return tmp_png
    elif which_cached("convert", shutil.which):
        result = subprocess.run(
            ["convert", str(source), str(tmp_png)],
            capture_output=True, text=True
        )
        if result.returncode == 0 and tmp_png.exists():
            return tmp_png

    # Fallback: FFmpeg
    if which_cached("ffmpeg", shutil.which):
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", str(source), str(tmp_png)],
            capture_output=True, text=True
        )
        if result.returncode == 0 and tmp_png.exists():
            return tmp_png

    tmp_png.unlink(missing_ok=True)
    raise RuntimeError(
        f"Could not convert {source.suffix.upper()} to PNG for OCR. "
        "Ensure 'sips' (macOS), ImageMagick, or FFmpeg is installed."
    )

_convert_heic_to_temp_png = _convert_image_to_temp_png


_ENCRYPTED_PDF_MARKERS = (
    "requires a password",
    "password for access",
    "incorrect password",
    "password-protected",
    "password protected",
    "cannot decrypt",
    "encrypted",
)


def _looks_like_encrypted_pdf_error(text: str) -> bool:
    lower = (text or "").lower()
    return any(marker in lower for marker in _ENCRYPTED_PDF_MARKERS)


def _is_pdf_encrypted_hint(source: Path) -> bool:
    """Best-effort check for PDF encryption via macOS metadata or PDF /Encrypt trailer key."""
    if which_cached("mdls", shutil.which):
        try:
            res = subprocess.run(
                ["mdls", "-name", "kMDItemSecurityMethod", "-raw", str(source)],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            )
            sec = (res.stdout or "").strip()
            if res.returncode == 0 and sec and sec != "(null)":
                return True
        except Exception:
            pass

    try:
        file_size = source.stat().st_size
        with source.open("rb") as f:
            if file_size <= 2 * 1024 * 1024:
                sample = f.read()
            else:
                head = f.read(65536)
                f.seek(max(0, file_size - 65536))
                tail = f.read(65536)
                sample = head + b"\n" + tail
        if re.search(rb"/Encrypt\s+\d+\s+\d+\s+R|/Encrypt\s*<<", sample):
            return True
    except Exception:
        pass
    return False


def _run_pdf_render_command(cmd) -> tuple:
    """Runs a PDF rendering command and returns (success, combined_diagnostic_output)."""
    LAST_COMMAND_STDERR.set("")
    LAST_COMMAND_STDOUT.set("")
    success, err = run_command(cmd)
    diag = "\n".join(
        part for part in (err, get_last_command_stderr(), get_last_command_stdout()) if part
    )
    return success, diag


def _clear_temp_pngs(temp_dir: Path):
    for p in temp_dir.glob("*.png"):
        try:
            p.unlink()
        except Exception:
            pass


def _convert_pdf_to_temp_images(source: Path):
    """
    Converts a PDF file to a directory of temporary PNG page images for OCR.
    Tries pdftoppm, Ghostscript (gs), ImageMagick (magick/convert), and sips (only when no dedicated PDF renderer exists).
    Returns (temp_dir_path, list_of_png_paths).
    Caller is responsible for removing temp_dir_path.
    """
    temp_dir = Path(tempfile.mkdtemp(prefix="convergent_pdf_ocr_"))
    attempted_renderers = []
    last_diag = ""

    def _abort(message: str):
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise RuntimeError(message)

    # 1. pdftoppm (poppler) - fast & native rendering
    if which_cached("pdftoppm", shutil.which):
        out_prefix = temp_dir / "page"
        success, diag = _run_pdf_render_command(
            ["pdftoppm", "-png", "-r", "300", str(source), str(out_prefix)]
        )
        pngs = sorted(list(temp_dir.glob("*.png")))
        if success and pngs:
            return temp_dir, pngs
        _clear_temp_pngs(temp_dir)
        if _looks_like_encrypted_pdf_error(diag):
            _abort(f"Cannot OCR encrypted or password-protected PDF: {source.name}")
        attempted_renderers.append("pdftoppm")
        if diag:
            last_diag = diag

    # 2. Ghostscript (gs)
    if which_cached("gs", shutil.which):
        resolved_source = Path(source).resolve()
        resolved_temp = Path(temp_dir).resolve()
        out_pattern = resolved_temp / "page_%04d.png"
        success, diag = _run_pdf_render_command([
            "gs", "-dNOPAUSE", "-dBATCH", "-dSAFER",
            f"--permit-file-read={resolved_source}",
            f"--permit-file-write={resolved_temp}/*",
            "-sDEVICE=png16m", "-r300",
            f"-sOUTPUTFILE={out_pattern}", str(resolved_source)
        ])
        pngs = sorted(list(temp_dir.glob("*.png")))
        if success and pngs:
            return temp_dir, pngs
        _clear_temp_pngs(temp_dir)
        if _looks_like_encrypted_pdf_error(diag):
            _abort(f"Cannot OCR encrypted or password-protected PDF: {source.name}")
        attempted_renderers.append("gs")
        if diag:
            last_diag = diag

    # 3. ImageMagick (magick / convert)
    im_cmd = "magick" if which_cached("magick", shutil.which) else ("convert" if which_cached("convert", shutil.which) else None)
    if im_cmd:
        out_pattern = temp_dir / "page_%04d.png"
        success, diag = _run_pdf_render_command([im_cmd, "-density", "300", str(source), str(out_pattern)])
        pngs = sorted(list(temp_dir.glob("*.png")))
        if success and pngs:
            return temp_dir, pngs
        _clear_temp_pngs(temp_dir)
        if _looks_like_encrypted_pdf_error(diag):
            _abort(f"Cannot OCR encrypted or password-protected PDF: {source.name}")
        attempted_renderers.append(im_cmd)
        if diag:
            last_diag = diag

    # 4. sips (macOS fallback only when no dedicated PDF renderer is available)
    if not attempted_renderers and which_cached("sips", shutil.which):
        if _is_pdf_encrypted_hint(source):
            _abort(f"Cannot OCR encrypted or password-protected PDF: {source.name}")
        out_png = temp_dir / "page_0001.png"
        success, diag = _run_pdf_render_command(
            ["sips", "-s", "format", "png", str(source), "--out", str(out_png)]
        )
        if success and out_png.exists() and out_png.stat().st_size > 0:
            return temp_dir, [out_png]
        _clear_temp_pngs(temp_dir)
        if _looks_like_encrypted_pdf_error(diag):
            _abort(f"Cannot OCR encrypted or password-protected PDF: {source.name}")
        if diag:
            last_diag = diag

    if attempted_renderers:
        if _is_pdf_encrypted_hint(source):
            _abort(f"Cannot OCR encrypted or password-protected PDF: {source.name}")
        detail = last_diag.splitlines()[-1].strip() if last_diag.strip() else "PDF may be encrypted, corrupted, or unreadable."
        _abort(f"Could not render PDF pages for OCR ({source.name}): {detail}")

    _abort(
        "Could not convert PDF pages to PNG for OCR. "
        "Ensure 'pdftoppm', 'gs' (Ghostscript), or ImageMagick is installed."
    )


class _EncryptedPDFError(RuntimeError):
    """Raised when a PDF is password-protected and cannot be read."""


def _is_meaningful_digital_text(text: str) -> bool:
    """Return True if extracted page text looks like real embedded digital text."""
    stripped = (text or "").strip()
    if not stripped:
        return False
    if len(stripped) >= 10:
        return True
    return len(re.findall(r"[^\W_]", stripped)) >= 3


def _extract_pdf_text_per_page(source: Path):
    """Extract embedded text per page from a PDF without rendering images.

    Priority: fitz (PyMuPDF) -> pypdf -> pdftotext CLI.
    Returns:
      - list[str] of per-page extracted texts if the PDF was parsed successfully
      - None if no extractor could parse the file (caller should fall back to render+OCR)
    Raises:
      - _EncryptedPDFError if the PDF is password-protected.
    """
    src_str = str(source)

    # 1. PyMuPDF (fitz)
    fitz = pdf_engine._get_fitz()
    if fitz is not None:
        try:
            with fitz.open(src_str) as doc:
                if getattr(doc, "needs_pass", False):
                    raise _EncryptedPDFError(f"Cannot OCR encrypted or password-protected PDF: {source.name}")
                if len(doc) > 0:
                    return [page.get_text("text") or "" for page in doc]
        except _EncryptedPDFError:
            raise
        except Exception:
            pass

    # 2. pypdf (already installed, pure Python)
    pypdf = pdf_engine._get_pypdf()
    if pypdf is not None:
        try:
            reader = pypdf.PdfReader(src_str)
            if reader.is_encrypted:
                decrypted = 0
                try:
                    decrypted = reader.decrypt("")
                except Exception:
                    decrypted = 0
                if not decrypted:
                    raise _EncryptedPDFError(f"Cannot OCR encrypted or password-protected PDF: {source.name}")
            if len(reader.pages) > 0:
                return [(page.extract_text() or "") for page in reader.pages]
        except _EncryptedPDFError:
            raise
        except Exception:
            pass

    # 3. pdftotext CLI (Poppler)
    if which_cached("pdftotext", shutil.which):
        try:
            code, stdout, stderr = run_command_output(["pdftotext", src_str, "-"])
            if code != 0:
                if _looks_like_encrypted_pdf_error(stderr or stdout):
                    raise _EncryptedPDFError(f"Cannot OCR encrypted or password-protected PDF: {source.name}")
            else:
                parts = stdout.split("\f")
                if parts and parts[-1] == "":
                    parts.pop()
                if parts:
                    return parts
        except _EncryptedPDFError:
            raise
        except Exception:
            pass

    return None


def _render_pdf_pages_subset_to_temp_images(source: Path, page_numbers: list):
    """Render only specific 1-indexed PDF pages to temporary PNGs for hybrid OCR.

    Returns (temp_dir, {page_num: png_path}) on success, or (None, None) on failure.
    """
    if not page_numbers:
        return None, {}
    temp_dir = Path(tempfile.mkdtemp(prefix="convergent_pdf_ocr_"))
    resolved_src = Path(source).resolve()
    resolved_temp = temp_dir.resolve()

    try:
        # 1. PyMuPDF (fitz)
        fitz = pdf_engine._get_fitz()
        if fitz is not None:
            try:
                page_map = {}
                zoom = 300.0 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                with fitz.open(str(resolved_src)) as doc:
                    for pno in page_numbers:
                        if is_current_request_cancelled():
                            raise RuntimeError("Operation cancelled.")
                        pix = doc.load_page(pno - 1).get_pixmap(matrix=mat, alpha=False)
                        out_p = resolved_temp / f"page_{pno:04d}.png"
                        pix.save(str(out_p))
                        page_map[pno] = out_p
                if len(page_map) == len(page_numbers):
                    return temp_dir, page_map
            except Exception:
                _clear_temp_pngs(temp_dir)

        # 2. pdftoppm single-page rendering (parallel across missing pages)
        if which_cached("pdftoppm", shutil.which):
            def _ppm_one(pno):
                if is_current_request_cancelled():
                    return pno, None
                sub = resolved_temp / f"p_{pno}"
                sub.mkdir(parents=True, exist_ok=True)
                ok, _ = _run_pdf_render_command([
                    "pdftoppm", "-png", "-r", "300", "-f", str(pno), "-l", str(pno),
                    str(resolved_src), str(sub / "page"),
                ])
                pngs = sorted(sub.glob("*.png"))
                return pno, (pngs[0] if ok and pngs else None)

            workers = min(len(page_numbers), os.cpu_count() or 4, 4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(contextvars.copy_context().run, _ppm_one, pno) for pno in page_numbers]
                page_map = {}
                for fut in futs:
                    pno, path = fut.result()
                    if path is not None:
                        page_map[pno] = path
            if len(page_map) == len(page_numbers):
                return temp_dir, page_map
            for item in list(temp_dir.iterdir()):
                shutil.rmtree(item, ignore_errors=True) if item.is_dir() else item.unlink(missing_ok=True)

        # 3. Ghostscript single-page rendering (parallel across missing pages)
        if which_cached("gs", shutil.which):
            def _gs_one(pno):
                if is_current_request_cancelled():
                    return pno, None
                out_p = resolved_temp / f"page_{pno:04d}.png"
                ok, _ = _run_pdf_render_command([
                    "gs", "-dNOPAUSE", "-dBATCH", "-dSAFER",
                    f"--permit-file-read={resolved_src}",
                    f"--permit-file-write={resolved_temp}/*",
                    "-sDEVICE=png16m", "-r300",
                    f"-dFirstPage={pno}", f"-dLastPage={pno}",
                    f"-sOUTPUTFILE={out_p}", str(resolved_src),
                ])
                return pno, (out_p if ok and out_p.exists() and out_p.stat().st_size > 0 else None)

            workers = min(len(page_numbers), os.cpu_count() or 4, 4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(contextvars.copy_context().run, _gs_one, pno) for pno in page_numbers]
                page_map = {}
                for fut in futs:
                    pno, path = fut.result()
                    if path is not None:
                        page_map[pno] = path
            if len(page_map) == len(page_numbers):
                return temp_dir, page_map
    except Exception:
        pass

    shutil.rmtree(temp_dir, ignore_errors=True)
    return None, None


def convert_image_to_text(source_path, target_ext="TXT", **kwargs):
    """
    Extracts text from PNG/JPG/HEIC/WEBP/PDF/etc. and saves it to a .txt, .md, .docx, or .pdf file.
    Returns: (bool, str) - Success status and error message or empty string.
    """
    source = Path(source_path)
    target_ext = target_ext.upper()
    output = source.with_suffix(f".{target_ext.lower()}")

    temp_dir = None
    ocr_sources = []
    # For text-first / hybrid PDF extraction: prefilled_pages maps 0-based page idx -> digital text
    prefilled_pages = None
    ocr_target_indices = None

    if source.suffix.lower() == ".pdf":
        try:
            extracted_pages = _extract_pdf_text_per_page(source)
        except _EncryptedPDFError as e:
            return False, str(e)

        if extracted_pages:
            digital_flags = [_is_meaningful_digital_text(t) for t in extracted_pages]
            if all(digital_flags):
                # Pure digital PDF: bypass image rendering and OCR completely
                prefilled_pages = [t.strip() for t in extracted_pages]
                ocr_sources = []
                ocr_target_indices = []
            elif any(digital_flags):
                # Hybrid PDF: keep digital pages and OCR only scanned pages
                prefilled_pages = [
                    t.strip() if is_dig else "" for t, is_dig in zip(extracted_pages, digital_flags)
                ]
                scanned_zero_indices = [i for i, is_dig in enumerate(digital_flags) if not is_dig]
                scanned_one_based = [i + 1 for i in scanned_zero_indices]
                sub_dir, page_map = _render_pdf_pages_subset_to_temp_images(source, scanned_one_based)
                if sub_dir is not None and page_map:
                    temp_dir = sub_dir
                    ocr_sources = [page_map[i + 1] for i in scanned_zero_indices]
                    ocr_target_indices = scanned_zero_indices
                else:
                    # Fallback: render full PDF and only OCR the missing scanned indices
                    try:
                        temp_dir, all_pngs = _convert_pdf_to_temp_images(source)
                    except RuntimeError as e:
                        return False, str(e)
                    if len(all_pngs) == len(extracted_pages):
                        ocr_sources = [all_pngs[i] for i in scanned_zero_indices]
                        ocr_target_indices = scanned_zero_indices
                    else:
                        prefilled_pages = None
                        ocr_sources = all_pngs
            else:
                # Pure scanned PDF: fall through to full render + parallel OCR
                try:
                    temp_dir, ocr_sources = _convert_pdf_to_temp_images(source)
                except RuntimeError as e:
                    return False, str(e)
        else:
            try:
                temp_dir, ocr_sources = _convert_pdf_to_temp_images(source)
            except RuntimeError as e:
                return False, str(e)
    else:
        ocr_sources = [source]

    def _ocr_single_source(ocr_src: Path) -> str:
        if is_current_request_cancelled():
            return ""
        text = ""
        # 1. Try macOS Vision first (zero installation, hardware-accelerated)
        if HAS_MACOS_VISION:
            try:
                text = _ocr_macos_native(ocr_src)
            except Exception:
                # If there's an error, fallback to Tesseract
                pass

        # 2. Fallback/Standard option: Tesseract CLI
        if not text:
            if is_current_request_cancelled():
                return ""
            iter_temp_png = None
            try:
                suffix = ocr_src.suffix.lower()
                if suffix in (".heic", ".heif"):
                    iter_temp_png = _convert_image_to_temp_png(ocr_src)
                    text = _ocr_tesseract(iter_temp_png)
                elif suffix == ".webp":
                    try:
                        text = _ocr_tesseract(ocr_src)
                    except RuntimeError:
                        iter_temp_png = _convert_image_to_temp_png(ocr_src)
                        text = _ocr_tesseract(iter_temp_png)
                else:
                    text = _ocr_tesseract(ocr_src)
            finally:
                if iter_temp_png is not None and iter_temp_png.exists():
                    iter_temp_png.unlink()
        return text

    try:
        if len(ocr_sources) > 1:
            max_workers = min(len(ocr_sources), os.cpu_count() or 4)
            parent_cap = CURRENT_CHILD_THREADS.get()
            page_thread_cap = compute_child_thread_limit(max_workers)
            if parent_cap is not None and page_thread_cap is not None:
                effective_cap = min(parent_cap, page_thread_cap)
            else:
                effective_cap = page_thread_cap if page_thread_cap is not None else parent_cap

            ordered_texts = [None] * len(ocr_sources)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {}
                for idx, ocr_src in enumerate(ocr_sources):
                    if is_current_request_cancelled():
                        break
                    ctx = contextvars.copy_context()
                    if effective_cap is not None:
                        ctx.run(CURRENT_CHILD_THREADS.set, effective_cap)
                    fut = executor.submit(ctx.run, _ocr_single_source, ocr_src)
                    future_to_idx[fut] = idx

                for fut in concurrent.futures.as_completed(future_to_idx):
                    if is_current_request_cancelled():
                        for rem in future_to_idx:
                            rem.cancel()
                        return False, "Operation cancelled."
                    idx = future_to_idx[fut]
                    ordered_texts[idx] = fut.result()

            if is_current_request_cancelled():
                return False, "Operation cancelled."
            ocr_results = [t or "" for t in ordered_texts]
        else:
            ocr_results = []
            for ocr_src in ocr_sources:
                if is_current_request_cancelled():
                    return False, "Operation cancelled."
                ocr_results.append(_ocr_single_source(ocr_src) or "")

        if prefilled_pages is not None:
            merged_pages = list(prefilled_pages)
            if ocr_target_indices:
                for page_idx, ocr_txt in zip(ocr_target_indices, ocr_results):
                    if ocr_txt and ocr_txt.strip():
                        merged_pages[page_idx] = ocr_txt.strip()
            page_texts = [t for t in merged_pages if t and t.strip()]
        else:
            page_texts = [t for t in ocr_results if t and t.strip()]

        combined_text = "\n\n".join(page_texts)

        # 3. Write/Compile extracted text to target format
        if target_ext in ("TXT", "MD"):
            with open(output, "w", encoding="utf-8") as f:
                f.write(combined_text)
            return True, ""
            
        elif target_ext == "DOCX":
            temp_md = source.with_suffix(".temp_ocr.md")
            try:
                with open(temp_md, "w", encoding="utf-8") as f:
                    f.write(combined_text)
                
                if which_cached("pandoc", shutil.which):
                    result = subprocess.run(
                        ["pandoc", str(temp_md), "-o", str(output)],
                        capture_output=True,
                        text=True
                    )
                    if result.returncode == 0:
                        return True, ""
                    return False, f"Pandoc docx compile failed: {result.stderr}"
                else:
                    return False, "Pandoc is required to output to DOCX. Install via: brew install pandoc"
            finally:
                if temp_md.exists():
                    temp_md.unlink()
                    
        elif target_ext == "PDF":
            if source.suffix.lower() == ".pdf" and not kwargs.get("allow_overwrite_source", False):
                try:
                    same_pdf = source.resolve() == output.resolve()
                except OSError:
                    same_pdf = str(source) == str(output)
                if same_pdf:
                    return (
                        False,
                        "Refusing to overwrite input PDF in-place during OCR-to-PDF conversion. "
                        "Specify a different output path.",
                    )

            temp_txt = None
            temp_typ = None
            temp_pdf = None
            try:
                fd_txt, temp_txt_path = tempfile.mkstemp(suffix="_ocr.txt")
                os.close(fd_txt)
                temp_txt = Path(temp_txt_path)
                temp_txt.write_text(combined_text, encoding="utf-8")

                fd_pdf, temp_pdf_path = tempfile.mkstemp(suffix="_ocr.pdf", dir=str(output.parent))
                os.close(fd_pdf)
                temp_pdf = Path(temp_pdf_path)

                def _typst_escape_string(text: str) -> str:
                    return text.replace("\\", "\\\\").replace('"', '\\"')

                # 1. Prefer Pandoc with explicit `-f plain` so raw OCR text (e.g. `<tag>`, `#`, `$`)
                #    is rendered literally instead of parsed as Markdown/HTML.
                if which_cached("pandoc", shutil.which):
                    result = subprocess.run(
                        ["pandoc", "-f", "plain", str(temp_txt), "-o", str(temp_pdf), "--pdf-engine=typst"],
                        capture_output=True,
                        text=True,
                    )
                    if result.returncode == 0 and temp_pdf.exists() and temp_pdf.stat().st_size > 0:
                        os.replace(str(temp_pdf), str(output))
                        temp_pdf = None
                        return True, ""

                # 2. Typst fallback using quoted string literals (never raw .md markup)
                if which_cached("typst", shutil.which):
                    fd_typ, temp_typ_path = tempfile.mkstemp(suffix="_ocr.typ")
                    os.close(fd_typ)
                    temp_typ = Path(temp_typ_path)
                    paragraphs = combined_text.split("\n\n") if combined_text else [""]
                    typ_lines = ["#set page(margin: 0.85in)", "#set text(size: 11pt)", ""]
                    for para in paragraphs:
                        lines = para.splitlines() or [""]
                        body = " + linebreak() + ".join(f'"{_typst_escape_string(line)}"' for line in lines)
                        typ_lines.append(f"#({body})")
                        typ_lines.append("")
                    temp_typ.write_text("\n".join(typ_lines), encoding="utf-8")
                    result = subprocess.run(
                        ["typst", "compile", str(temp_typ), str(temp_pdf)],
                        capture_output=True,
                        text=True,
                    )
                    if result.returncode == 0 and temp_pdf.exists() and temp_pdf.stat().st_size > 0:
                        os.replace(str(temp_pdf), str(output))
                        temp_pdf = None
                        return True, ""

                # 3. Last resort: Pandoc `-f plain` with default PDF engine
                if which_cached("pandoc", shutil.which):
                    result = subprocess.run(
                        ["pandoc", "-f", "plain", str(temp_txt), "-o", str(temp_pdf)],
                        capture_output=True,
                        text=True,
                    )
                    if result.returncode == 0 and temp_pdf.exists() and temp_pdf.stat().st_size > 0:
                        os.replace(str(temp_pdf), str(output))
                        temp_pdf = None
                        return True, ""

                return False, "Failed to compile PDF. Typst or Pandoc (with a PDF engine) is required."
            finally:
                for p in (temp_txt, temp_typ, temp_pdf):
                    if p is not None and p.exists():
                        p.unlink(missing_ok=True)
                    
        return False, f"Unsupported target format: {target_ext}"
    except Exception as e:
        return False, str(e)
    finally:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

def _ocr_macos_native(image_path: Path) -> str:
    if not HAS_MACOS_VISION:
        raise ImportError("macOS Vision is unavailable (install pyobjc-framework-Vision on unsupported setups)")

    prefer_ane = False
    try:
        from customs.npu import get_npu_enabled
        prefer_ane = get_npu_enabled()
    except Exception:
        prefer_ane = False

    if macos_vision.is_available():
        return macos_vision.recognize_text(
            image_path, accurate=True, prefer_ane=prefer_ane
        )

    objc, NSURL, VNImageRequestHandler, VNRecognizeTextRequest = _load_macos_vision()

    def _run_vision():
        url = NSURL.fileURLWithPath_(str(image_path.resolve()))
        handler = VNImageRequestHandler.alloc().initWithURL_options_(url, None)

        request = VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(0)  # 0 = Accurate, 1 = Fast

        success, error = handler.performRequests_error_([request], None)
        if not success:
            raise RuntimeError("macOS Vision OCR failed")

        results = request.results()
        if not results:
            return ""

        text_lines = []
        for r in results:
            candidates = r.topCandidates_(1)
            if candidates:
                text_lines.append(candidates[0].string())

        return "\n".join(text_lines)

    if hasattr(objc, "autorelease_pool"):
        with objc.autorelease_pool():
            return _run_vision()
    return _run_vision()

def _ocr_tesseract(image_path: Path) -> str:
    if not which_cached("tesseract", shutil.which):
        raise FileNotFoundError("Tesseract is not installed. Install via: brew install tesseract")
    code, stdout, stderr = run_command_output(["tesseract", str(image_path.resolve()), "stdout"])
    if code != 0:
        raise RuntimeError(f"Tesseract OCR failed: {stderr}")
    return stdout
