import os
import re
import struct
import subprocess
import sys
import shutil
from pathlib import Path
from customs.run_command import run_command, which_cached
from modules import macos_image

_SINGLE_FRAME_TARGETS = frozenset({"JPG", "PNG", "BMP", "HEIC", "HEIF", "AVIF"})
_PRIMARY_FRAME_SOURCES = frozenset({".heic", ".heif", ".dng", ".arw", ".avif"})
_MAGICK_STRIP_FLAGS = ("+profile", "!icc,*")
_IN_PROCESS_TARGETS = frozenset({"JPG", "PNG", "WEBP", "BMP", "TIF"})
_IN_PROCESS_SKIP_SOURCES = frozenset({".svg", ".arw", ".dng", ".heic", ".heif", ".avif"})

_UNLOADED = object()
_PYVIPS_MOD = _UNLOADED
_PIL_MOD = _UNLOADED


def _get_pyvips():
    global _PYVIPS_MOD
    if _PYVIPS_MOD is _UNLOADED:
        try:
            import pyvips  # type: ignore
            _PYVIPS_MOD = pyvips
        except Exception:
            _PYVIPS_MOD = None
    return _PYVIPS_MOD


def _get_pil():
    global _PIL_MOD
    if _PIL_MOD is _UNLOADED:
        try:
            from PIL import Image, ImageOps  # type: ignore
            _PIL_MOD = (Image, ImageOps)
        except Exception:
            _PIL_MOD = None
    return _PIL_MOD


def _prepare_pil_image(im, target_upper: str, pil_image_mod):
    has_alpha = (
        im.mode in ("RGBA", "LA", "PA", "RGBa", "La")
        or "A" in im.getbands()
        or "transparency" in im.info
    )
    if target_upper in ("JPG", "BMP"):
        if has_alpha:
            rgba = im.convert("RGBA")
            bg = pil_image_mod.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            return bg
        if im.mode != "RGB":
            return im.convert("RGB")
        return im
    if target_upper == "WEBP":
        if im.mode not in ("RGB", "RGBA"):
            return im.convert("RGBA" if has_alpha else "RGB")
        return im
    if im.mode == "CMYK":
        return im.convert("RGB")
    return im


def _convert_image_in_process(
    source: Path,
    output: Path,
    target_upper: str,
    strip_metadata: bool = False,
):
    """In-process raster conversion via libvips (pyvips) or Pillow.

    Skips SVG, RAW (.arw/.dng), HEIC/HEIF/AVIF, and animated GIFs, preserves
    EXIF orientation and ICC profiles, and flattens transparency over white
    for JPG/BMP. Returns (True, "") on success or (False, reason) for fallback.
    """
    if target_upper not in _IN_PROCESS_TARGETS:
        return False, f"Target {target_upper} not handled in-process"
    if source.suffix.lower() in _IN_PROCESS_SKIP_SOURCES:
        return False, f"Source {source.suffix} skipped by in-process path"

    # 1. pyvips (libvips C library, fastest if installed)
    pyvips = _get_pyvips()
    if pyvips is not None:
        try:
            img = pyvips.Image.new_from_file(str(source), access="sequential")
            if source.suffix.lower() == ".gif":
                if img.get_typeof("n-pages") != 0 and int(img.get("n-pages")) > 1:
                    return False, "Animated GIF skipped"
            img = img.autorot()
            if target_upper in ("JPG", "BMP") and img.hasalpha():
                img = img.flatten(background=[255, 255, 255])
            save_kwargs = {}
            if target_upper in ("JPG", "WEBP"):
                save_kwargs["Q"] = 90
            if strip_metadata:
                save_kwargs["keep"] = "icc"
            img.write_to_file(str(output), **save_kwargs)
            if output.exists() and output.stat().st_size > 0:
                return True, ""
        except Exception:
            if output.exists():
                try:
                    output.unlink()
                except Exception:
                    pass

    # 2. Pillow (PIL.Image)
    pil = _get_pil()
    if pil is not None:
        Image, ImageOps = pil
        fmt_map = {"JPG": "JPEG", "PNG": "PNG", "WEBP": "WEBP", "BMP": "BMP", "TIF": "TIFF"}
        try:
            with Image.open(source) as im:
                if getattr(im, "is_animated", False):
                    return False, "Animated image skipped"
                # Force pixel decode so truncated/dummy bytes in tests fall back cleanly
                im.load()
                icc_profile = im.info.get("icc_profile")
                im = ImageOps.exif_transpose(im)
                exif_bytes = None
                if not strip_metadata:
                    try:
                        exif = im.getexif()
                        if exif:
                            exif_bytes = exif.tobytes()
                    except Exception:
                        exif_bytes = im.info.get("exif")
                out_im = _prepare_pil_image(im, target_upper, Image)
                save_kwargs = {}
                if target_upper in ("JPG", "WEBP"):
                    save_kwargs["quality"] = 90
                if icc_profile and target_upper in ("JPG", "PNG", "WEBP", "TIF"):
                    save_kwargs["icc_profile"] = icc_profile
                if exif_bytes and target_upper in ("JPG", "PNG", "WEBP", "TIF"):
                    save_kwargs["exif"] = exif_bytes
                out_im.save(str(output), format=fmt_map[target_upper], **save_kwargs)
            if output.exists() and output.stat().st_size > 0:
                return True, ""
        except Exception:
            if output.exists():
                try:
                    output.unlink()
                except Exception:
                    pass

    return False, ""


def _is_animated_gif(source: Path) -> bool:
    """Return True if source is a multi-frame animated GIF."""
    if source.suffix.lower() != ".gif":
        return False
    pil = _get_pil()
    if pil is not None:
        Image, _ = pil
        try:
            with Image.open(source) as im:
                return bool(getattr(im, "is_animated", False) or getattr(im, "n_frames", 1) > 1)
        except Exception:
            pass
    # Lightweight GIF87a/89a graphic-control/image-descriptor frame count fallback
    try:
        data = source.read_bytes()
        if not data.startswith((b"GIF87a", b"GIF89a")):
            return False
        # Count Image Separator bytes (0x2C) conservatively only via ImageMagick if available
        magick = which_cached("magick", shutil.which)
        if magick:
            res = subprocess.run(
                [magick, "identify", "-format", "%n\n", str(source)],
                capture_output=True, text=True, timeout=10,
            )
            if res.returncode == 0 and res.stdout.strip():
                return int(res.stdout.strip().splitlines()[0]) > 1
    except Exception:
        pass
    return False


def _magick_input_arg(source: Path, target_upper: str) -> str:
    """Select primary frame [0] when converting multi-image containers to single-frame targets."""
    if target_upper in _SINGLE_FRAME_TARGETS or source.suffix.lower() in _PRIMARY_FRAME_SOURCES:
        return f"{source}[0]"
    return str(source)


def required_dependencies(source_format, target_format, strip_metadata=False, **options):
    if sys.platform == "darwin" and source_format != "SVG":
        if macos_image.is_available() and target_format in macos_image.SUPPORTED_TARGETS:
            return []
        if (
            which_cached("sips", shutil.which)
            and target_format in ("JPG", "PNG", "TIF", "BMP", "GIF", "PDF")
            and not strip_metadata
        ):
            return []
    return ["imagemagick"]


def convert_heic(source, target_ext, strip_metadata=False):
    """Converts HEIC/HEIF image files by delegating to convert_image."""
    return convert_image(source, target_ext, strip_metadata=strip_metadata)

def _read_jpeg_exif_orientation(source: Path):
    """Read EXIF Orientation tag (1-8) directly from JPEG APP1 header."""
    if source.suffix.lower() not in (".jpg", ".jpeg"):
        return None
    try:
        with open(source, "rb") as f:
            if f.read(2) != b"\xff\xd8":
                return None
            while True:
                marker = f.read(2)
                if len(marker) < 2 or marker[0] != 0xFF:
                    return None
                if marker[1] == 0xDA or marker[1] == 0xD9:  # SOS / EOI
                    return None
                if marker[1] == 0x00 or 0xD0 <= marker[1] <= 0xD7:
                    continue
                seg_len_bytes = f.read(2)
                if len(seg_len_bytes) < 2:
                    return None
                seg_len = struct.unpack(">H", seg_len_bytes)[0]
                if seg_len < 2:
                    return None
                payload = f.read(seg_len - 2)
                if marker[1] == 0xE1 and payload.startswith(b"Exif\x00\x00"):
                    tiff = payload[6:]
                    if len(tiff) < 8:
                        return None
                    endian = "<" if tiff[:2] == b"II" else (">" if tiff[:2] == b"MM" else None)
                    if not endian:
                        return None
                    ifd0_offset = struct.unpack(endian + "I", tiff[4:8])[0]
                    if ifd0_offset + 2 > len(tiff):
                        return None
                    num_entries = struct.unpack(endian + "H", tiff[ifd0_offset : ifd0_offset + 2])[0]
                    for i in range(num_entries):
                        pos = ifd0_offset + 2 + i * 12
                        if pos + 12 > len(tiff):
                            break
                        tag, _typ, _cnt, val_off = struct.unpack(endian + "HHII", tiff[pos : pos + 12])
                        if tag == 0x0112:
                            orient = struct.unpack(endian + "H", tiff[pos + 8 : pos + 10])[0]
                            return orient if 1 <= orient <= 8 else None
                    return None
    except Exception:
        return None
    return None


def _extract_svg_fallback_size(source: Path) -> str:
    """Infer WxH fallback canvas size from <svg> width/height/viewBox attributes."""
    try:
        head = source.read_text(encoding="utf-8", errors="ignore")[:8192]
        m_svg = re.search(r"<svg\b([^>]*)>", head, re.IGNORECASE | re.DOTALL)
        if not m_svg:
            return "1024x1024"
        attrs = m_svg.group(1)
        m_vb = re.search(r'viewBox\s*=\s*["\']([^"\']+)["\']', attrs, re.IGNORECASE)
        if m_vb:
            parts = [p for p in re.split(r"[\s,]+", m_vb.group(1).strip()) if p]
            if len(parts) == 4:
                vb_w = max(1, int(round(float(parts[2]))))
                vb_h = max(1, int(round(float(parts[3]))))
                return f"{vb_w}x{vb_h}"
        m_w = re.search(r'\bwidth\s*=\s*["\']?\s*([0-9]+(?:\.[0-9]+)?)', attrs, re.IGNORECASE)
        m_h = re.search(r'\bheight\s*=\s*["\']?\s*([0-9]+(?:\.[0-9]+)?)', attrs, re.IGNORECASE)
        w_val = max(1, int(round(float(m_w.group(1))))) if m_w else None
        h_val = max(1, int(round(float(m_h.group(1))))) if m_h else None
        if w_val and h_val:
            return f"{w_val}x{h_val}"
        dim = w_val or h_val
        if dim:
            return f"{dim}x{dim}"
    except Exception:
        pass
    return "1024x1024"


def _get_sips_orientation_flags(source: Path):
    """Return sips transform flags to normalize EXIF orientation (values 2-8)."""
    orient_map = {
        2: ["-f", "horizontal"],
        3: ["-r", "180"],
        4: ["-f", "vertical"],
        5: ["-r", "90", "-f", "vertical"],
        6: ["-r", "90"],
        7: ["-r", "270", "-f", "vertical"],
        8: ["-r", "270"],
    }
    jpeg_orient = _read_jpeg_exif_orientation(source)
    if jpeg_orient is not None:
        return orient_map.get(jpeg_orient, [])
    try:
        proc = subprocess.run(
            ["sips", "-g", "orientation", str(source)],
            capture_output=True,
            text=True,
        )
        for line in proc.stdout.splitlines():
            if "orientation:" in line.lower():
                val_str = line.split(":", 1)[1].strip().split()[0]
                orient = int(val_str)
                return orient_map.get(orient, [])
    except Exception:
        pass
    return []


def convert_image(source, target_ext, strip_metadata=False):
    output = source.with_suffix(f".{target_ext.lower()}")
    target_upper = target_ext.upper()
    magick_path = which_cached("magick", shutil.which)
    convert_path = None if magick_path else which_cached("convert", shutil.which)
    has_magick = bool(magick_path or convert_path)
    cmd_name = "magick" if magick_path else ("convert" if convert_path else "magick")
    
    try:
        is_inplace = os.path.samefile(source, output) if (source.exists() and output.exists()) else (source.resolve() == output.resolve())
    except OSError:
        is_inplace = (source.resolve() == output.resolve())
    target_dest = output
    if is_inplace:
        output = source.with_name(f"{source.stem}.tmp_conv_{target_ext.lower()}")
    
    res, err = False, ""
    try:
        # Preserve all frames for animated GIF -> GIF (never route through single-frame sips)
        if source.suffix.lower() == ".gif" and target_upper == "GIF" and _is_animated_gif(source):
            if has_magick:
                cmd = [cmd_name, str(source)]
                if strip_metadata:
                    cmd.extend(_MAGICK_STRIP_FLAGS)
                cmd.append(str(output))
                res, err = run_command(cmd)
            else:
                res, err = False, "ImageMagick is required to convert animated GIFs without losing frames."

        # SVG conversion with high quality density and transparency flattening settings
        elif source.suffix.lower() == ".svg":
            if target_upper in ("JPG", "BMP"):
                # For JPG/BMP, since they do not support transparency, flatten on a clean white background
                base_flags = [cmd_name, "-density", "300", "-background", "white"]
                post_flags = ["-alpha", "remove", "-alpha", "off"]
            else:
                # For formats supporting transparency (PNG, WEBP, PDF), maintain transparent background
                base_flags = [cmd_name, "-density", "300", "-background", "none"]
                post_flags = []
            if strip_metadata:
                post_flags.extend(_MAGICK_STRIP_FLAGS)
            cmd = base_flags + [str(source)] + post_flags + [str(output)]
            res, err = run_command(cmd)
            if not res and err and "must specify image size" in err.lower():
                fallback_size = _extract_svg_fallback_size(source)
                retry_cmd = base_flags + ["-size", fallback_size, str(source)] + post_flags + [str(output)]
                res, err = run_command(retry_cmd)
            if not res and err and "unable to read font" in err.lower():
                err = (
                    f"{err.rstrip()} "
                    "(Hint: system/Freetype font missing for SVG <text>; install system fonts or rasterize/outline text in the SVG.)"
                )

        # Prefer macOS CoreImage / ImageIO for supported raster targets (preserves ICC profiles & HDR gain maps)
        elif (
            sys.platform == "darwin"
            and target_upper in macos_image.SUPPORTED_TARGETS
            and macos_image.is_available()
        ):
            res, err = macos_image.convert_with_coreimage(
                source, output, target_upper, strip_metadata=strip_metadata
            )

        # In-process raster fast path (pyvips -> Pillow) for formats/platforms not handled by CoreImage
        if source.suffix.lower() != ".svg" and not res:
            ok_ip, err_ip = _convert_image_in_process(
                source, output, target_upper, strip_metadata=strip_metadata
            )
            if ok_ip:
                res, err = True, ""
            elif err_ip and not err:
                err = err_ip

        # Fallback on macOS: sips / ImageMagick when CoreImage did not handle the conversion
        if source.suffix.lower() != ".svg" and not res and sys.platform == "darwin" and which_cached("sips", shutil.which):
            sips_targets = {
                "JPG": "jpeg",
                "PNG": "png",
                "TIF": "tiff",
                "BMP": "bmp",
                "GIF": "gif",
                "PDF": "pdf"
            }
            is_raw = source.suffix.lower() in (".arw", ".dng")
            magick_src = _magick_input_arg(source, target_upper)
            if is_raw and (target_upper not in sips_targets or (strip_metadata and has_magick)):
                # Convert raw to temp PNG first using sips, then use magick to convert PNG to target
                temp_png = source.with_suffix(".temp.png")
                try:
                    success, sips_err = run_command(["sips", "-s", "format", "png", str(source), "--out", str(temp_png)])
                    if not success or not temp_png.exists() or temp_png.stat().st_size == 0:
                        res, err = False, f"Failed to convert raw to temp PNG: {sips_err or 'empty or missing output'}"
                    else:
                        cmd = [cmd_name, str(temp_png), "-auto-orient"]
                        if strip_metadata:
                            cmd.extend(_MAGICK_STRIP_FLAGS)
                        cmd.append(str(output))
                        res, err = run_command(cmd)
                finally:
                    if temp_png.exists():
                        temp_png.unlink()
            elif target_upper in sips_targets and not strip_metadata:
                orient_flags = _get_sips_orientation_flags(source)
                if orient_flags and has_magick and not is_raw:
                    # Bake EXIF rotation into pixels cleanly without stripping metadata
                    cmd = [cmd_name, magick_src, "-auto-orient", str(output)]
                    res, err = run_command(cmd)
                else:
                    sips_cmd = ["sips", "-s", "format", sips_targets[target_upper]]
                    if orient_flags:
                        sips_cmd += orient_flags + ["-s", "orientation", "1"]
                    sips_cmd += [str(source), "--out", str(output)]
                    res, err = run_command(sips_cmd)
                    if res and (not output.exists() or output.stat().st_size == 0):
                        res, err = False, err or f"sips produced no valid output for {source.name}."
                    elif not res and has_magick and not is_raw:
                        # Fallback to ImageMagick if sips fails
                        cmd = [cmd_name, magick_src, "-auto-orient", str(output)]
                        res, err = run_command(cmd)
            else:
                cmd = [cmd_name, magick_src, "-auto-orient"]
                if strip_metadata:
                    cmd.extend(_MAGICK_STRIP_FLAGS)
                cmd.append(str(output))
                res, err = run_command(cmd)
        elif source.suffix.lower() != ".svg" and not res and (has_magick or not err):
            cmd = [cmd_name, _magick_input_arg(source, target_upper), "-auto-orient"]
            if strip_metadata:
                cmd.extend(_MAGICK_STRIP_FLAGS)
            cmd.append(str(output))
            res, err = run_command(cmd)

        if res and (not output.exists() or output.stat().st_size == 0):
            res = False
            err = err or f"Image conversion produced no valid output for {source.name}."

        if is_inplace:
            if res and output.exists():
                output.replace(target_dest)
            elif output.exists():
                output.unlink()

        return res, err
    except Exception as e:
        if is_inplace and output.exists():
            output.unlink()
        return False, str(e)

