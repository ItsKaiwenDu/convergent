"""macOS-native CoreImage / ImageIO image converter using stdlib ctypes.

Preserves wide-gamut ICC color profiles (e.g. Display P3) and ISO 21496-1 HDR
gain maps for HEIC, Apple ProRAW DNG, and other ImageIO-supported formats
without requiring PyObjC, Xcode, or external CLI tools.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

SUPPORTED_TARGETS = frozenset({"JPG", "HEIC", "HEIF", "PNG", "TIF"})
HDR_GAINMAP_TARGETS = frozenset({"JPG", "HEIC", "HEIF"})

_c_void_p = ctypes.c_void_p
_c_char_p = ctypes.c_char_p
_c_bool = ctypes.c_bool
_c_int = ctypes.c_int
_c_float = ctypes.c_float
_c_double = ctypes.c_double
_c_size_t = ctypes.c_size_t


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", _c_double), ("y", _c_double)]


class _CGSize(ctypes.Structure):
    _fields_ = [("width", _c_double), ("height", _c_double)]


class _CGRect(ctypes.Structure):
    _fields_ = [("origin", _CGPoint), ("size", _CGSize)]


class _MacOSBridge:
    """Lazy-initialized ctypes bindings for macOS CoreImage & ImageIO."""

    def __init__(self) -> None:
        self.objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        self.cf = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
        self.cg = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        self.imageio = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ImageIO.framework/ImageIO"
        )
        self.ci = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreImage.framework/CoreImage"
        )
        ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/Foundation.framework/Foundation"
        )

        # Objective-C runtime
        self.objc.objc_getClass.restype = _c_void_p
        self.objc.objc_getClass.argtypes = [_c_char_p]
        self.objc.sel_registerName.restype = _c_void_p
        self.objc.sel_registerName.argtypes = [_c_char_p]
        self.objc.objc_autoreleasePoolPush.restype = _c_void_p
        self.objc.objc_autoreleasePoolPush.argtypes = []
        self.objc.objc_autoreleasePoolPop.restype = None
        self.objc.objc_autoreleasePoolPop.argtypes = [_c_void_p]

        # Typed objc_msgSend wrappers (ABI-safe on both arm64 and x86_64)
        msg_addr = ctypes.cast(self.objc.objc_msgSend, _c_void_p).value
        self._msg_addr = msg_addr
        self.msg0 = self._fn(_c_void_p)
        self.msg1 = self._fn(_c_void_p, _c_void_p)
        self.msg2 = self._fn(_c_void_p, _c_void_p, _c_void_p)
        self.msg_void_2 = self._fn(None, _c_void_p, _c_void_p)
        self.msg_float = self._fn(_c_float)
        self.msg_int = self._fn(_c_int)
        self.msg_bool = self._fn(_c_bool)
        self.msg_cstr = self._fn(_c_char_p)
        self.msg_bool_num = self._fn(_c_void_p, _c_bool)
        self.msg_double_num = self._fn(_c_void_p, _c_double)
        self.msg_4double = self._fn(
            _c_void_p, _c_double, _c_double, _c_double, _c_double
        )
        self.msg_crop = self._fn(_c_void_p, _CGRect)
        self.msg_write_jpg = self._fn(
            _c_bool,
            _c_void_p,
            _c_void_p,
            _c_void_p,
            _c_void_p,
            ctypes.POINTER(_c_void_p),
        )
        self.msg_write_fmt = self._fn(
            _c_bool,
            _c_void_p,
            _c_void_p,
            _c_int,
            _c_void_p,
            _c_void_p,
            ctypes.POINTER(_c_void_p),
        )

        # CoreFoundation / CoreGraphics / ImageIO C APIs
        self.cf.CFRelease.restype = None
        self.cf.CFRelease.argtypes = [_c_void_p]
        self.cf.CFDictionaryGetValue.restype = _c_void_p
        self.cf.CFDictionaryGetValue.argtypes = [_c_void_p, _c_void_p]

        self.cg.CGColorSpaceCreateWithName.restype = _c_void_p
        self.cg.CGColorSpaceCreateWithName.argtypes = [_c_void_p]
        self.cg.CGColorSpaceGetModel.restype = _c_int
        self.cg.CGColorSpaceGetModel.argtypes = [_c_void_p]
        self.cg.CGColorSpaceUsesExtendedRange.restype = _c_bool
        self.cg.CGColorSpaceUsesExtendedRange.argtypes = [_c_void_p]
        self.cg.CGColorSpaceRelease.restype = None
        self.cg.CGColorSpaceRelease.argtypes = [_c_void_p]

        self.imageio.CGImageSourceCreateWithURL.restype = _c_void_p
        self.imageio.CGImageSourceCreateWithURL.argtypes = [_c_void_p, _c_void_p]
        self.imageio.CGImageSourceGetCount.restype = _c_size_t
        self.imageio.CGImageSourceGetCount.argtypes = [_c_void_p]
        self.imageio.CGImageSourceGetPrimaryImageIndex.restype = _c_size_t
        self.imageio.CGImageSourceGetPrimaryImageIndex.argtypes = [_c_void_p]
        self.imageio.CGImageSourceCopyPropertiesAtIndex.restype = _c_void_p
        self.imageio.CGImageSourceCopyPropertiesAtIndex.argtypes = [
            _c_void_p,
            _c_size_t,
            _c_void_p,
        ]

        # Classes
        self.cls_nsstring = self.objc.objc_getClass(b"NSString")
        self.cls_nsurl = self.objc.objc_getClass(b"NSURL")
        self.cls_nsnumber = self.objc.objc_getClass(b"NSNumber")
        self.cls_nsmutabledict = self.objc.objc_getClass(b"NSMutableDictionary")
        self.cls_ciimage = self.objc.objc_getClass(b"CIImage")
        self.cls_cicontext = self.objc.objc_getClass(b"CIContext")
        self.cls_cicolor = self.objc.objc_getClass(b"CIColor")

        # Selectors
        self.sel_str_utf8 = self.objc.sel_registerName(b"stringWithUTF8String:")
        self.sel_utf8_str = self.objc.sel_registerName(b"UTF8String")
        self.sel_file_url = self.objc.sel_registerName(b"fileURLWithPath:")
        self.sel_num_bool = self.objc.sel_registerName(b"numberWithBool:")
        self.sel_num_double = self.objc.sel_registerName(b"numberWithDouble:")
        self.sel_bool_val = self.objc.sel_registerName(b"boolValue")
        self.sel_int_val = self.objc.sel_registerName(b"intValue")
        self.sel_dict = self.objc.sel_registerName(b"dictionary")
        self.sel_set_obj = self.objc.sel_registerName(b"setObject:forKey:")
        self.sel_img_url_opts = self.objc.sel_registerName(
            b"imageWithContentsOfURL:options:"
        )
        self.sel_img_color = self.objc.sel_registerName(b"imageWithColor:")
        self.sel_color_rgba = self.objc.sel_registerName(
            b"colorWithRed:green:blue:alpha:"
        )
        self.sel_composite_over = self.objc.sel_registerName(
            b"imageByCompositingOverImage:"
        )
        self.sel_crop = self.objc.sel_registerName(b"imageByCroppingToRect:")
        self.sel_set_props = self.objc.sel_registerName(b"imageBySettingProperties:")
        self.sel_props = self.objc.sel_registerName(b"properties")
        self.sel_colorspace = self.objc.sel_registerName(b"colorSpace")
        self.sel_headroom = self.objc.sel_registerName(b"contentHeadroom")
        self.sel_responds = self.objc.sel_registerName(b"respondsToSelector:")
        self.sel_context = self.objc.sel_registerName(b"context")
        self.sel_loc_desc = self.objc.sel_registerName(b"localizedDescription")
        self.sel_write_jpg = self.objc.sel_registerName(
            b"writeJPEGRepresentationOfImage:toURL:colorSpace:options:error:"
        )
        self.sel_write_heif = self.objc.sel_registerName(
            b"writeHEIFRepresentationOfImage:toURL:format:colorSpace:options:error:"
        )
        self.sel_write_png = self.objc.sel_registerName(
            b"writePNGRepresentationOfImage:toURL:format:colorSpace:options:error:"
        )
        self.sel_write_tiff = self.objc.sel_registerName(
            b"writeTIFFRepresentationOfImage:toURL:format:colorSpace:options:error:"
        )

        # Constants (dynamic lookup for macOS version compatibility)
        self.k_apply_orient = self._sym(self.ci, "kCIImageApplyOrientationProperty")
        self.k_expand_hdr = self._sym(self.ci, "kCIImageExpandToHDR")
        self.k_hdr_image = self._sym(self.ci, "kCIImageRepresentationHDRImage")
        self.k_quality = self._sym(
            self.imageio, "kCGImageDestinationLossyCompressionQuality"
        )
        self.k_prop_width = self._sym(self.imageio, "kCGImagePropertyPixelWidth")
        self.k_prop_height = self._sym(self.imageio, "kCGImagePropertyPixelHeight")
        self.k_prop_orient = self._sym(self.imageio, "kCGImagePropertyOrientation")
        self.k_prop_alpha = self._sym(self.imageio, "kCGImagePropertyHasAlpha")
        self.k_cs_srgb = self._sym(self.cg, "kCGColorSpaceSRGB")
        self.k_cs_p3 = self._sym(self.cg, "kCGColorSpaceDisplayP3")
        self.k_format_rgba8 = _c_int.in_dll(self.ci, "kCIFormatRGBA8").value

        if not (
            self.cls_ciimage
            and self.cls_cicontext
            and self.k_apply_orient
            and self.k_cs_srgb
        ):
            raise RuntimeError("Required macOS CoreImage symbols are unavailable")

    def _fn(self, restype, *argtypes):
        return ctypes.CFUNCTYPE(restype, _c_void_p, _c_void_p, *argtypes)(
            self._msg_addr
        )

    @staticmethod
    def _sym(lib, name: str) -> Optional[int]:
        try:
            return _c_void_p.in_dll(lib, name).value
        except ValueError:
            return None

    def nsstr(self, value: str) -> int:
        return self.msg1(
            self.cls_nsstring, self.sel_str_utf8, value.encode("utf-8")
        )

    def nsurl(self, path: Path) -> int:
        return self.msg1(self.cls_nsurl, self.sel_file_url, self.nsstr(str(path)))

    def nsbool(self, value: bool) -> int:
        return self.msg_bool_num(self.cls_nsnumber, self.sel_num_bool, value)

    def nsdouble(self, value: float) -> int:
        return self.msg_double_num(self.cls_nsnumber, self.sel_num_double, value)

    def nsdict(self, pairs: dict) -> int:
        d = self.msg0(self.cls_nsmutabledict, self.sel_dict)
        for k, v in pairs.items():
            if k and v:
                self.msg_void_2(d, self.sel_set_obj, v, k)
        return d

    def nserror_text(self, err_ptr: _c_void_p) -> str:
        if not err_ptr.value:
            return ""
        ns_desc = self.msg0(err_ptr.value, self.sel_loc_desc)
        if not ns_desc:
            return ""
        raw = self.msg_cstr(ns_desc, self.sel_utf8_str)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def inspect_source(self, src_url: int) -> Tuple[int, int, int, bool]:
        """Return (frame_count, oriented_width, oriented_height, has_alpha)."""
        img_src = self.imageio.CGImageSourceCreateWithURL(src_url, None)
        if not img_src:
            return 0, 0, 0, False
        try:
            count = int(self.imageio.CGImageSourceGetCount(img_src))
            if count <= 0:
                return 0, 0, 0, False
            primary = self.imageio.CGImageSourceGetPrimaryImageIndex(img_src)
            props = self.imageio.CGImageSourceCopyPropertiesAtIndex(
                img_src, primary, None
            )
            if not props:
                return count, 0, 0, False
            try:
                w_obj = (
                    self.cf.CFDictionaryGetValue(props, self.k_prop_width)
                    if self.k_prop_width
                    else None
                )
                h_obj = (
                    self.cf.CFDictionaryGetValue(props, self.k_prop_height)
                    if self.k_prop_height
                    else None
                )
                o_obj = (
                    self.cf.CFDictionaryGetValue(props, self.k_prop_orient)
                    if self.k_prop_orient
                    else None
                )
                a_obj = (
                    self.cf.CFDictionaryGetValue(props, self.k_prop_alpha)
                    if self.k_prop_alpha
                    else None
                )
                width = self.msg_int(w_obj, self.sel_int_val) if w_obj else 0
                height = self.msg_int(h_obj, self.sel_int_val) if h_obj else 0
                orient = self.msg_int(o_obj, self.sel_int_val) if o_obj else 1
                has_alpha = bool(self.msg_bool(a_obj, self.sel_bool_val)) if a_obj else False
                if orient in (5, 6, 7, 8):
                    width, height = height, width
                return count, width, height, has_alpha
            finally:
                self.cf.CFRelease(props)
        finally:
            self.cf.CFRelease(img_src)


_BRIDGE_LOCK = threading.Lock()
_BRIDGE: Optional[_MacOSBridge] = None
_BRIDGE_FAILED = False


def _get_bridge() -> Optional[_MacOSBridge]:
    global _BRIDGE, _BRIDGE_FAILED
    if sys.platform != "darwin":
        return None
    if _BRIDGE is not None:
        return _BRIDGE
    if _BRIDGE_FAILED:
        return None
    with _BRIDGE_LOCK:
        if _BRIDGE is not None:
            return _BRIDGE
        if _BRIDGE_FAILED:
            return None
        try:
            _BRIDGE = _MacOSBridge()
        except Exception:
            _BRIDGE_FAILED = True
            return None
        return _BRIDGE


def is_available() -> bool:
    """Return True if macOS CoreImage / ImageIO conversion is available."""
    return _get_bridge() is not None


def convert_with_coreimage(
    source: Path,
    output: Path,
    target_upper: str,
    strip_metadata: bool = False,
    jpeg_quality: float = 0.90,
) -> Tuple[bool, str]:
    """Convert an image via macOS CoreImage preserving color profile & HDR gain map.

    Returns (True, "") on success, or (False, reason) so callers can fall back.
    """
    if target_upper not in SUPPORTED_TARGETS:
        return False, f"Target {target_upper} not handled by CoreImage"

    bridge = _get_bridge()
    if bridge is None:
        return False, "macOS CoreImage bridge unavailable"

    pool = bridge.objc.objc_autoreleasePoolPush()
    owned_cs = None
    try:
        src_url = bridge.nsurl(source)
        dst_url = bridge.nsurl(output)

        count, width, height, has_alpha = bridge.inspect_source(src_url)
        if count <= 0:
            return False, "ImageIO could not decode source image"
        # Do not flatten animated GIFs through single-frame CoreImage
        if source.suffix.lower() == ".gif" and count > 1:
            return False, "Animated GIF skipped by CoreImage"

        sdr_opts = bridge.nsdict({bridge.k_apply_orient: bridge.nsbool(True)})
        sdr_img = bridge.msg2(
            bridge.cls_ciimage, bridge.sel_img_url_opts, src_url, sdr_opts
        )
        if not sdr_img:
            return False, "CIImage failed to load source image"

        hdr_img = None
        has_hdr = False
        if (
            target_upper in HDR_GAINMAP_TARGETS
            and bridge.k_expand_hdr
            and bridge.k_hdr_image
        ):
            hdr_opts = bridge.nsdict(
                {
                    bridge.k_apply_orient: bridge.nsbool(True),
                    bridge.k_expand_hdr: bridge.nsbool(True),
                }
            )
            cand_hdr = bridge.msg2(
                bridge.cls_ciimage, bridge.sel_img_url_opts, src_url, hdr_opts
            )
            if cand_hdr and bridge._fn(_c_bool, _c_void_p)(
                cand_hdr, bridge.sel_responds, bridge.sel_headroom
            ):
                headroom = float(bridge.msg_float(cand_hdr, bridge.sel_headroom))
                if headroom > 1.01:
                    hdr_img = cand_hdr
                    has_hdr = True

        # Preserve source ICC color space (Display P3, sRGB, Adobe RGB, Grayscale)
        cs = bridge.msg0(sdr_img, bridge.sel_colorspace)
        if not cs:
            fallback_name = (
                bridge.k_cs_p3 if (has_hdr and bridge.k_cs_p3) else bridge.k_cs_srgb
            )
            owned_cs = bridge.cg.CGColorSpaceCreateWithName(fallback_name)
            cs = owned_cs
        else:
            model = bridge.cg.CGColorSpaceGetModel(cs)  # 0=monochrome, 1=RGB
            is_extended = bool(bridge.cg.CGColorSpaceUsesExtendedRange(cs))
            if is_extended or model not in (0, 1):
                fallback_name = (
                    bridge.k_cs_p3
                    if (has_hdr and bridge.k_cs_p3)
                    else bridge.k_cs_srgb
                )
                owned_cs = bridge.cg.CGColorSpaceCreateWithName(fallback_name)
                cs = owned_cs

        # Flatten alpha over white when converting transparent images to JPEG
        if target_upper == "JPG" and has_alpha and width > 0 and height > 0:
            orig_props = None if strip_metadata else bridge.msg0(sdr_img, bridge.sel_props)
            white_color = bridge.msg_4double(
                bridge.cls_cicolor, bridge.sel_color_rgba, 1.0, 1.0, 1.0, 1.0
            )
            white_bg = bridge.msg1(
                bridge.cls_ciimage, bridge.sel_img_color, white_color
            )
            composited = bridge.msg1(sdr_img, bridge.sel_composite_over, white_bg)
            rect = _CGRect(_CGPoint(0.0, 0.0), _CGSize(float(width), float(height)))
            sdr_img = bridge.msg_crop(composited, bridge.sel_crop, rect)
            if orig_props:
                sdr_img = bridge.msg1(sdr_img, bridge.sel_set_props, orig_props)

        if strip_metadata:
            empty_props = bridge.nsdict({})
            sdr_img = bridge.msg1(sdr_img, bridge.sel_set_props, empty_props)
            if hdr_img:
                hdr_img = bridge.msg1(hdr_img, bridge.sel_set_props, empty_props)

        write_opts_map = {}
        if target_upper in ("JPG", "HEIC", "HEIF") and bridge.k_quality:
            write_opts_map[bridge.k_quality] = bridge.nsdouble(jpeg_quality)
        if has_hdr and hdr_img and bridge.k_hdr_image:
            write_opts_map[bridge.k_hdr_image] = hdr_img
        write_opts = bridge.nsdict(write_opts_map)

        ctx = bridge.msg0(bridge.cls_cicontext, bridge.sel_context)
        err_ptr = _c_void_p(0)

        if target_upper == "JPG":
            ok = bridge.msg_write_jpg(
                ctx,
                bridge.sel_write_jpg,
                sdr_img,
                dst_url,
                cs,
                write_opts,
                ctypes.byref(err_ptr),
            )
        elif target_upper in ("HEIC", "HEIF"):
            ok = bridge.msg_write_fmt(
                ctx,
                bridge.sel_write_heif,
                sdr_img,
                dst_url,
                bridge.k_format_rgba8,
                cs,
                write_opts,
                ctypes.byref(err_ptr),
            )
        elif target_upper == "PNG":
            ok = bridge.msg_write_fmt(
                ctx,
                bridge.sel_write_png,
                sdr_img,
                dst_url,
                bridge.k_format_rgba8,
                cs,
                write_opts,
                ctypes.byref(err_ptr),
            )
        elif target_upper == "TIF":
            ok = bridge.msg_write_fmt(
                ctx,
                bridge.sel_write_tiff,
                sdr_img,
                dst_url,
                bridge.k_format_rgba8,
                cs,
                write_opts,
                ctypes.byref(err_ptr),
            )
        else:
            return False, f"Unsupported target: {target_upper}"

        if not ok:
            return False, bridge.nserror_text(err_ptr) or f"CoreImage write failed for {target_upper}"
        if not output.exists() or output.stat().st_size == 0:
            return False, f"CoreImage produced empty output for {source.name}"
        return True, ""
    except Exception as exc:
        return False, str(exc)
    finally:
        if owned_cs:
            bridge.cg.CGColorSpaceRelease(owned_cs)
        bridge.objc.objc_autoreleasePoolPop(pool)
