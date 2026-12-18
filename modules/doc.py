import os
import subprocess
import shutil
import sys
import threading
import uuid
from pathlib import Path
from customs.run_command import run_command, is_current_request_cancelled, which_cached

def required_dependencies(source_format, target_format, md_pdf_mode=None, **options):
    if source_format == "MD":
        if target_format == "PDF":
            return [] if md_pdf_mode == "raw" else ["pandoc", "typst"]
        return ["pandoc"]
    if source_format == "HTML":
        if target_format == "PDF":
            if _get_soffice_path() or _get_chrome_path():
                return []
            return ["pandoc", "typst"]
    if source_format == "TXT":
        if target_format == "PDF":
            if md_pdf_mode == "raw" and sys.platform == "darwin":
                return []
            if _get_soffice_path():
                return []
            if which_cached("pandoc", shutil.which) and (which_cached("typst", shutil.which) or which_cached("pdflatex", shutil.which)):
                return []
            return ["pandoc", "typst"]
        if target_format == "MD":
            return []
        return [] if _get_soffice_path() and not which_cached("pandoc", shutil.which) else ["pandoc"]
    if target_format == "PDF" or source_format == "PPTX":
        if _get_soffice_path():
            return []
        return ["libreoffice"]
    return [] if _get_soffice_path() and not which_cached("pandoc", shutil.which) else ["pandoc"]


def convert_with_temp_files(source, output, run_conv_fn):
    """
    Copies input files to a temp directory inside Convergent workspace
    to bypass macOS TCC / sandbox restrictions on folders like Downloads.
    Runs conversion function run_conv_fn(temp_source, temp_output),
    and then copies output back to original destination.
    """
    from customs.file_process import get_convergent_tmp_dir
    tmp_dir = get_convergent_tmp_dir()
    
    unique_id = uuid.uuid4().hex
    temp_source = tmp_dir / f"{unique_id}{source.suffix}"
    temp_output = tmp_dir / f"{unique_id}{output.suffix}"
    
    try:
        shutil.copy2(source, temp_source)
        success, err = run_conv_fn(temp_source, temp_output)
        if success:
            if temp_output.exists():
                shutil.copy2(temp_output, output)
                return True, ""
            else:
                return False, "Conversion succeeded but output file was not created."
        return False, err
    except Exception as e:
        return False, f"Workspace temporary file operation failed: {e}"
    finally:
        try:
            if temp_source.exists(): temp_source.unlink()
            if temp_output.exists(): temp_output.unlink()
        except:
            pass

_libreoffice_warned = False
_LO_SEMAPHORE = threading.BoundedSemaphore(min(4, os.cpu_count() or 4))

def _get_soffice_path():
    if sys.platform == "darwin":
        app_path = "/Applications/LibreOffice.app/Contents/MacOS/soffice"
        if Path(app_path).exists():
            return app_path
    return which_cached("soffice", shutil.which) or which_cached("libreoffice", shutil.which)

def _run_libreoffice(temp_src, temp_out, convert_to, cwd=None, retries=1):
    """
    Runs headless LibreOffice with an isolated per-invocation UserInstallation
    profile URI, bounded concurrency, and automatic retry on transient failure.
    """
    soffice_path = _get_soffice_path()
    if not soffice_path:
        return False, "LibreOffice not found."

    outdir = str(temp_out.parent)
    expected_ext = convert_to.split(":", 1)[0].lower()
    lo_out = temp_out.parent / f"{temp_src.stem}.{expected_ext}"
    last_err = ""

    for _attempt in range(retries + 1):
        if is_current_request_cancelled():
            return False, "Operation cancelled."

        if lo_out.exists() and lo_out != temp_src:
            try:
                lo_out.unlink()
            except OSError:
                pass

        prof_dir = temp_out.parent / f".lo_prof_{uuid.uuid4().hex[:8]}"
        cmd = [
            soffice_path,
            f"-env:UserInstallation={prof_dir.resolve().as_uri()}",
            "--headless",
            "--norestore",
            "--nodefault",
            "--nofirststartwizard",
            "--convert-to", convert_to,
            "--outdir", outdir,
            str(temp_src),
        ]
        try:
            with _LO_SEMAPHORE:
                success, err = run_command(cmd, cwd=cwd)
        finally:
            shutil.rmtree(prof_dir, ignore_errors=True)

        if success:
            if lo_out.exists() and lo_out.stat().st_size > 0:
                if lo_out != temp_out:
                    shutil.move(str(lo_out), str(temp_out))
                return True, ""
            last_err = err or "LibreOffice exited without producing an output file."
        else:
            last_err = err or "LibreOffice conversion failed."

        if is_current_request_cancelled():
            return False, "Operation cancelled."

    return False, last_err

def convert_office(source, target_ext):
    target_upper = target_ext.upper()
    if target_upper == "PDF":
        output = source.with_suffix(".pdf")
        has_libreoffice = bool(_get_soffice_path())
        
        def run_conv(temp_src, temp_out):
            # Use LibreOffice whenever installed; never silently degrade to Pandoc+Typst
            if _get_soffice_path():
                return _run_libreoffice(temp_src, temp_out, "pdf")
                
            global _libreoffice_warned
            if not _libreoffice_warned:
                _libreoffice_warned = True
                try:
                    from customs.console import console
                    console.print(
                        "[yellow]⚠ Warning: LibreOffice not found. Office document conversions (DOCX/PPTX/RTF) "
                        "will fall back to Pandoc, which may result in layout and styling differences.[/yellow]"
                    )
                    console.print(
                        "[dim]Tip: Install LibreOffice for high-fidelity, 1-to-1 conversions: brew install --cask libreoffice[/dim]"
                    )
                except Exception:
                    pass

            # Try converting using typst as PDF engine first, as typst is fast and clean
            res_path = str(source.parent.resolve())
            success, err = run_command(["pandoc", str(temp_src), "-o", str(temp_out), "--pdf-engine=typst", f"--resource-path={res_path}"], cwd=str(source.parent))
            if success:
                return True, ""
            # Fallback to default pandoc behavior (which usually uses LaTeX/pdflatex)
            success_fb, err_fb = run_command(["pandoc", str(temp_src), "-o", str(temp_out), f"--resource-path={res_path}"], cwd=str(source.parent))
            if success_fb:
                return True, ""
            return False, err or err_fb

        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""

        if has_libreoffice:
            return False, (
                f"Failed to convert {source.suffix[1:].upper()} to PDF with LibreOffice.\n"
                f"Error details: {err}"
            )
            
        return False, (
            f"Failed to convert {source.suffix[1:].upper()} to PDF.\n"
            "This requires 'libreoffice' for high-fidelity Office document conversion.\n"
            "Install LibreOffice via: brew install --cask libreoffice\n"
            f"Error details: {err}"
        )

    elif target_upper == "HTML":
        output = source.with_suffix(".html")

        def run_conv(temp_src, temp_out):
            res_path = str(source.parent.resolve())
            success, err = run_command(["pandoc", "-s", "--embed-resources", "--standalone", f"--resource-path={res_path}", str(temp_src), "-o", str(temp_out)], cwd=str(source.parent))
            if success:
                return True, ""

            # Fallback to LibreOffice headless
            if _get_soffice_path():
                success_lo, err_lo = _run_libreoffice(temp_src, temp_out, "html")
                if success_lo:
                    return True, ""
                return False, err_lo or err or "LibreOffice produced no output HTML file"
            return False, err

        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""

        return False, (
            f"Failed to convert {source.suffix[1:].upper()} to HTML.\n"
            "This usually requires 'pandoc' or 'libreoffice'.\n"
            "Install via: brew install pandoc\n"
            f"Error details: {err}"
        )

    return False, f"Unsupported target format: {target_ext}"

def convert_markdown(source, target_ext, md_pdf_mode=None, **kwargs):
    target_ext = target_ext.upper()
    output = source.with_suffix(f".{target_ext.lower()}")
    resource_dir = kwargs.get("resource_dir")
    res_path = str(Path(resource_dir).resolve() if resource_dir else source.parent.resolve())
    
    if target_ext == "HTML":
        def run_conv(temp_src, temp_out):
            return run_command(["pandoc", "-s", "--embed-resources", "--standalone", f"--resource-path={res_path}", str(temp_src), "-o", str(temp_out)], cwd=res_path)
            
        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""
        return False, f"Markdown to HTML requires 'pandoc'.\nInstall via: brew install pandoc\nError details: {err}"
        
    elif target_ext == "TXT":
        def run_conv(temp_src, temp_out):
            return run_command(["pandoc", str(temp_src), "-t", "plain", "-o", str(temp_out)])
            
        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""
        try:
            shutil.copy2(source, output)
            return True, ""
        except Exception as e:
            return False, f"Failed to copy plain text file: {e}"
            
    elif target_ext == "PDF":
        if md_pdf_mode and str(md_pdf_mode).lower() == "raw":
            if sys.platform != "darwin":
                return False, "Raw PDF conversion is only supported on macOS."
            
            def run_conv(temp_src, temp_out):
                try:
                    with open(temp_out, "wb") as out_file:
                        result = subprocess.run(["/usr/sbin/cupsfilter", str(temp_src)], stdout=out_file, stderr=subprocess.PIPE)
                    if result.returncode == 0:
                        return True, ""
                    return False, f"cupsfilter failed: {result.stderr.decode('utf-8')}"
                except Exception as e:
                    return False, f"cupsfilter execution failed: {e}"
                    
            success, err = convert_with_temp_files(source, output, run_conv)
            if success:
                return True, ""
            return False, f"Raw PDF conversion failed: {err}"
        else:
            def run_conv(temp_src, temp_out):
                success, err = run_command(["pandoc", str(temp_src), "-o", str(temp_out), "--pdf-engine=typst", f"--resource-path={res_path}"], cwd=res_path)
                if success:
                    return True, ""
                
                success_fb, err_fb = run_command(["typst", "compile", "--root", res_path, str(temp_src), str(temp_out)], cwd=res_path)
                if success_fb:
                    return True, ""
                return False, err or err_fb
                
            success, err = convert_with_temp_files(source, output, run_conv)
            if success:
                return True, ""
            return False, (
                "Human-friendly Markdown to PDF requires 'pandoc' and 'typst' (or just 'typst').\n"
                "Install via: brew install pandoc typst\n"
                f"Error details: {err}"
            )
            
    return False, f"Unsupported target format: {target_ext}"

def _get_chrome_path():
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return which_cached("chromium", shutil.which) or which_cached("google-chrome", shutil.which) or which_cached("chrome", shutil.which)

def convert_html(source, target_ext, **kwargs):
    target_ext = target_ext.upper()
    output = source.with_suffix(f".{target_ext.lower()}")
    resource_dir = kwargs.get("resource_dir")
    res_path = str(Path(resource_dir).resolve() if resource_dir else source.parent.resolve())

    if target_ext == "PDF":
        def run_conv(temp_src, temp_out):
            if res_path and temp_src.exists():
                try:
                    html_text = temp_src.read_text(encoding="utf-8", errors="ignore")
                    if "<base " not in html_text.lower():
                        base_tag = f'<base href="file://{res_path}/">\n'
                        if "<head>" in html_text.lower():
                            idx = html_text.lower().find("<head>") + 6
                            html_text = html_text[:idx] + "\n" + base_tag + html_text[idx:]
                        else:
                            html_text = base_tag + html_text
                        temp_src.write_text(html_text, encoding="utf-8")
                except Exception:
                    pass

            if _get_soffice_path():
                success_lo, _ = _run_libreoffice(temp_src, temp_out, "pdf:writer_web_pdf_Export", cwd=res_path)
                if success_lo:
                    return True, ""

            chrome_path = _get_chrome_path()
            if chrome_path:
                cmd = [
                    chrome_path,
                    "--headless=new",
                    "--disable-gpu",
                    "--allow-file-access-from-files",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={temp_out}",
                    str(temp_src)
                ]
                try:
                    res = subprocess.run(cmd, capture_output=True, timeout=5, cwd=res_path)
                    if res.returncode == 0 and temp_out.exists() and temp_out.stat().st_size > 0:
                        return True, ""
                except Exception:
                    pass

            success_typst, err_typst = run_command(["pandoc", str(temp_src), "-o", str(temp_out), "--pdf-engine=typst", f"--resource-path={res_path}"], cwd=res_path)
            if success_typst and temp_out.exists() and temp_out.stat().st_size > 0:
                return True, ""

            return False, (
                "Failed to convert HTML to PDF.\n"
                "Requires LibreOffice, Google Chrome, or Pandoc + Typst.\n"
                "Install LibreOffice via: brew install --cask libreoffice\n"
                f"Error details: {err_typst if 'err_typst' in locals() else ''}"
            )

        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""
        return False, err

    elif target_ext == "MD":
        def run_conv(temp_src, temp_out):
            return run_command(["pandoc", f"--resource-path={res_path}", str(temp_src), "-t", "markdown", "-o", str(temp_out)], cwd=res_path)

        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""
        return False, f"HTML to Markdown requires 'pandoc'.\nInstall via: brew install pandoc\nError details: {err}"

    elif target_ext == "TXT":
        def run_conv(temp_src, temp_out):
            return run_command(["pandoc", f"--resource-path={res_path}", str(temp_src), "-t", "plain", "-o", str(temp_out)], cwd=res_path)

        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""
        return False, f"HTML to plain text requires 'pandoc'.\nInstall via: brew install pandoc\nError details: {err}"

    elif target_ext in ("DOCX", "RTF"):
        def run_conv(temp_src, temp_out):
            # Pandoc natively writes docx and rtf
            success, err = run_command(["pandoc", f"--resource-path={res_path}", str(temp_src), "-o", str(temp_out)], cwd=res_path)
            if success:
                return True, ""

            # Fallback to LibreOffice headless
            if _get_soffice_path():
                success_lo, err_lo = _run_libreoffice(temp_src, temp_out, target_ext.lower())
                if success_lo:
                    return True, ""
                return False, err_lo or err
            return False, err

        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""
        return False, (
            f"Failed to convert HTML to {target_ext}.\n"
            "This usually requires 'pandoc' or 'libreoffice'.\n"
            "Install via: brew install pandoc\n"
            f"Error details: {err}"
        )

    return False, f"Unsupported target format: {target_ext}"

def convert_txt(source, target_ext, md_pdf_mode=None, **kwargs):
    target_ext = target_ext.upper()
    output = source.with_suffix(f".{target_ext.lower()}")
    resource_dir = kwargs.get("resource_dir")
    res_path = str(Path(resource_dir).resolve() if resource_dir else source.parent.resolve())

    if target_ext == "PDF":
        if md_pdf_mode and str(md_pdf_mode).lower() == "raw":
            if sys.platform != "darwin":
                return False, "Raw PDF conversion is only supported on macOS."

            def run_conv(temp_src, temp_out):
                try:
                    with open(temp_out, "wb") as out_file:
                        result = subprocess.run(["/usr/sbin/cupsfilter", str(temp_src)], stdout=out_file, stderr=subprocess.PIPE)
                    if result.returncode == 0:
                        return True, ""
                    return False, f"cupsfilter failed: {result.stderr.decode('utf-8')}"
                except Exception as e:
                    return False, f"cupsfilter execution failed: {e}"

            success, err = convert_with_temp_files(source, output, run_conv)
            if success:
                return True, ""
            return False, f"Raw PDF conversion failed: {err}"
        else:
            def run_conv(temp_src, temp_out):
                # Try Pandoc with typst first
                success, err = run_command(["pandoc", str(temp_src), "-o", str(temp_out), "--pdf-engine=typst", f"--resource-path={res_path}"], cwd=res_path)
                if success and temp_out.exists() and temp_out.stat().st_size > 0:
                    return True, ""

                # Try LibreOffice headless
                if _get_soffice_path():
                    success_lo, _ = _run_libreoffice(temp_src, temp_out, "pdf", cwd=res_path)
                    if success_lo:
                        return True, ""

                # Fallback to cupsfilter on macOS
                if sys.platform == "darwin" and Path("/usr/sbin/cupsfilter").exists():
                    try:
                        with open(temp_out, "wb") as out_file:
                            result = subprocess.run(["/usr/sbin/cupsfilter", str(temp_src)], stdout=out_file, stderr=subprocess.PIPE)
                        if result.returncode == 0 and temp_out.exists() and temp_out.stat().st_size > 0:
                            return True, ""
                    except Exception:
                        pass

                return False, (
                    "Failed to convert TXT to PDF.\n"
                    "Requires Pandoc + Typst, LibreOffice, or cupsfilter.\n"
                    "Install via: brew install pandoc typst\n"
                    f"Error details: {err}"
                )

            success, err = convert_with_temp_files(source, output, run_conv)
            if success:
                return True, ""
            return False, err

    elif target_ext == "HTML":
        def run_conv(temp_src, temp_out):
            # Try Pandoc first
            success, err = run_command(["pandoc", "-s", "--embed-resources", "--standalone", f"--resource-path={res_path}", str(temp_src), "-o", str(temp_out)], cwd=res_path)
            if success and temp_out.exists() and temp_out.stat().st_size > 0:
                return True, ""

            # Fallback to LibreOffice headless
            if _get_soffice_path():
                success_lo, _ = _run_libreoffice(temp_src, temp_out, "html", cwd=res_path)
                if success_lo:
                    return True, ""

            return False, f"TXT to HTML requires 'pandoc' or 'libreoffice'.\nInstall via: brew install pandoc\nError details: {err}"

        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""
        return False, err

    elif target_ext == "MD":
        def run_conv(temp_src, temp_out):
            # Pandoc converts plain text to markdown cleanly
            success, err = run_command(["pandoc", str(temp_src), "-t", "markdown", "-o", str(temp_out)])
            if success and temp_out.exists():
                return True, ""
            # Fallback: Plain text is valid markdown
            try:
                shutil.copy2(temp_src, temp_out)
                return True, ""
            except Exception as e:
                return False, f"Failed to convert TXT to MD: {e}"

        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""
        return False, err

    elif target_ext in ("DOCX", "RTF"):
        def run_conv(temp_src, temp_out):
            # Try Pandoc first
            success, err = run_command(["pandoc", str(temp_src), "-o", str(temp_out)], cwd=res_path)
            if success and temp_out.exists() and temp_out.stat().st_size > 0:
                return True, ""

            # Fallback to LibreOffice headless
            if _get_soffice_path():
                success_lo, err_lo = _run_libreoffice(temp_src, temp_out, target_ext.lower(), cwd=res_path)
                if success_lo:
                    return True, ""
                return False, err_lo or err
            return False, err

        success, err = convert_with_temp_files(source, output, run_conv)
        if success:
            return True, ""
        return False, (
            f"Failed to convert TXT to {target_ext}.\n"
            "This usually requires 'pandoc' or 'libreoffice'.\n"
            "Install via: brew install pandoc\n"
            f"Error details: {err}"
        )

    return False, f"Unsupported target format: {target_ext}"
