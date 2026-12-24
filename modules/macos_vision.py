"""macOS-native Vision framework OCR bridge using stdlib ctypes.

Calls VNRecognizeTextRequest directly through libobjc.A.dylib so Apple Vision
OCR works on macOS without requiring PyObjC. When prefer_ane=True (controlled
by `make npu on`), explicitly selects MLNeuralEngineComputeDevice for any
compute stage that advertises it, falling back silently to Apple's default
compute-device placement whenever unavailable or unsupported.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from pathlib import Path
from typing import Optional

_c_void_p = ctypes.c_void_p
_c_char_p = ctypes.c_char_p
_c_bool = ctypes.c_bool
_c_long = ctypes.c_long
_c_size_t = ctypes.c_size_t


class _VisionBridge:
    """Lazy-initialized ctypes bindings for macOS Vision & optional CoreML."""

    def __init__(self) -> None:
        self.objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/Foundation.framework/Foundation"
        )
        self.vision = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/Vision.framework/Vision"
        )
        try:
            self.coreml = ctypes.cdll.LoadLibrary(
                "/System/Library/Frameworks/CoreML.framework/CoreML"
            )
        except OSError:
            self.coreml = None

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
        self.msg_void_0 = self._fn(None)
        self.msg1 = self._fn(_c_void_p, _c_void_p)
        self.msg2 = self._fn(_c_void_p, _c_void_p, _c_void_p)
        self.msg_void_2 = self._fn(None, _c_void_p, _c_void_p)
        self.msg_void_long = self._fn(None, _c_long)
        self.msg_cstr = self._fn(_c_char_p)
        self.msg_bool_sel = self._fn(_c_bool, _c_void_p)
        self.msg_is_kind = self._fn(_c_bool, _c_void_p)
        self.msg_count = self._fn(_c_size_t)
        self.msg_obj_at = self._fn(_c_void_p, _c_size_t)
        self.msg_top_candidates = self._fn(_c_void_p, _c_size_t)
        self.msg_obj_err = self._fn(_c_void_p, ctypes.POINTER(_c_void_p))
        self.msg_perform = self._fn(_c_bool, _c_void_p, ctypes.POINTER(_c_void_p))

        # Classes
        self.cls_nsstring = self.objc.objc_getClass(b"NSString")
        self.cls_nsurl = self.objc.objc_getClass(b"NSURL")
        self.cls_nsarray = self.objc.objc_getClass(b"NSArray")
        self.cls_vn_handler = self.objc.objc_getClass(b"VNImageRequestHandler")
        self.cls_vn_text_req = self.objc.objc_getClass(b"VNRecognizeTextRequest")
        self.cls_ml_ane = (
            self.objc.objc_getClass(b"MLNeuralEngineComputeDevice")
            if self.coreml is not None
            else None
        )

        # Selectors
        self.sel_alloc = self.objc.sel_registerName(b"alloc")
        self.sel_init = self.objc.sel_registerName(b"init")
        self.sel_release = self.objc.sel_registerName(b"release")
        self.sel_str_utf8 = self.objc.sel_registerName(b"stringWithUTF8String:")
        self.sel_utf8_str = self.objc.sel_registerName(b"UTF8String")
        self.sel_file_url = self.objc.sel_registerName(b"fileURLWithPath:")
        self.sel_array_with_obj = self.objc.sel_registerName(b"arrayWithObject:")
        self.sel_count = self.objc.sel_registerName(b"count")
        self.sel_obj_at = self.objc.sel_registerName(b"objectAtIndex:")
        self.sel_all_keys = self.objc.sel_registerName(b"allKeys")
        self.sel_obj_for_key = self.objc.sel_registerName(b"objectForKey:")
        self.sel_responds = self.objc.sel_registerName(b"respondsToSelector:")
        self.sel_is_kind = self.objc.sel_registerName(b"isKindOfClass:")
        self.sel_loc_desc = self.objc.sel_registerName(b"localizedDescription")
        self.sel_init_url_opts = self.objc.sel_registerName(b"initWithURL:options:")
        self.sel_set_level = self.objc.sel_registerName(b"setRecognitionLevel:")
        self.sel_perform = self.objc.sel_registerName(b"performRequests:error:")
        self.sel_results = self.objc.sel_registerName(b"results")
        self.sel_top_candidates = self.objc.sel_registerName(b"topCandidates:")
        self.sel_string = self.objc.sel_registerName(b"string")
        self.sel_supported_stages = self.objc.sel_registerName(
            b"supportedComputeStageDevicesAndReturnError:"
        )
        self.sel_set_compute_device = self.objc.sel_registerName(
            b"setComputeDevice:forComputeStage:"
        )

        # Optional macOS 14+ symbol for main compute stage
        self.k_stage_main = self._sym(self.vision, "VNComputeStageMain")

        # Optional CoreML C function to inspect advertised compute devices
        self._ml_all_devices = None
        if self.coreml is not None:
            try:
                fn = self.coreml.MLAllComputeDevices
                fn.restype = _c_void_p
                fn.argtypes = []
                self._ml_all_devices = fn
            except AttributeError:
                self._ml_all_devices = None

        if not (
            self.cls_nsstring
            and self.cls_nsurl
            and self.cls_nsarray
            and self.cls_vn_handler
            and self.cls_vn_text_req
        ):
            raise RuntimeError("Required macOS Vision symbols are unavailable")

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

    def nserror_text(self, err_ptr: _c_void_p) -> str:
        if not err_ptr.value:
            return ""
        ns_desc = self.msg0(err_ptr.value, self.sel_loc_desc)
        if not ns_desc:
            return ""
        raw = self.msg_cstr(ns_desc, self.sel_utf8_str)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _select_neural_engine_if_supported(self, request: int) -> bool:
        """Select MLNeuralEngineComputeDevice for any Vision stage that offers it."""
        if not self.cls_ml_ane:
            return False
        if not (
            self.msg_bool_sel(request, self.sel_responds, self.sel_supported_stages)
            and self.msg_bool_sel(
                request, self.sel_responds, self.sel_set_compute_device
            )
        ):
            return False
        try:
            err_ptr = _c_void_p(0)
            stage_dict = self.msg_obj_err(
                request, self.sel_supported_stages, ctypes.byref(err_ptr)
            )
            if not stage_dict or err_ptr.value:
                return False

            stage_keys = []
            if self.k_stage_main:
                main_devices = self.msg1(
                    stage_dict, self.sel_obj_for_key, self.k_stage_main
                )
                if main_devices:
                    stage_keys.append(self.k_stage_main)
            if not stage_keys:
                all_keys = self.msg0(stage_dict, self.sel_all_keys)
                if all_keys:
                    n_keys = int(self.msg_count(all_keys, self.sel_count))
                    for ki in range(n_keys):
                        stage_keys.append(
                            self.msg_obj_at(all_keys, self.sel_obj_at, ki)
                        )

            selected_any = False
            for stage_key in stage_keys:
                devices = self.msg1(stage_dict, self.sel_obj_for_key, stage_key)
                if not devices:
                    continue
                n_devs = int(self.msg_count(devices, self.sel_count))
                for di in range(n_devs):
                    dev = self.msg_obj_at(devices, self.sel_obj_at, di)
                    if dev and self.msg_is_kind(dev, self.sel_is_kind, self.cls_ml_ane):
                        self.msg_void_2(
                            request, self.sel_set_compute_device, dev, stage_key
                        )
                        selected_any = True
                        break
            return selected_any
        except Exception:
            return False


_BRIDGE_LOCK = threading.Lock()
_BRIDGE: Optional[_VisionBridge] = None
_BRIDGE_FAILED = False


def _get_bridge() -> Optional[_VisionBridge]:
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
            _BRIDGE = _VisionBridge()
        except Exception:
            _BRIDGE_FAILED = True
            return None
        return _BRIDGE


def is_available() -> bool:
    """Return True if macOS Vision OCR via stdlib ctypes is available."""
    return _get_bridge() is not None


def has_neural_engine_device() -> bool:
    """Return True if CoreML currently advertises an MLNeuralEngineComputeDevice."""
    bridge = _get_bridge()
    if bridge is None or not bridge.cls_ml_ane or bridge._ml_all_devices is None:
        return False
    pool = bridge.objc.objc_autoreleasePoolPush()
    try:
        devices = bridge._ml_all_devices()
        if not devices:
            return False
        count = int(bridge.msg_count(devices, bridge.sel_count))
        for idx in range(count):
            dev = bridge.msg_obj_at(devices, bridge.sel_obj_at, idx)
            if dev and bridge.msg_is_kind(dev, bridge.sel_is_kind, bridge.cls_ml_ane):
                return True
        return False
    except Exception:
        return False
    finally:
        bridge.objc.objc_autoreleasePoolPop(pool)


def recognize_text(
    image_path: Path,
    accurate: bool = True,
    prefer_ane: bool = False,
) -> str:
    """Run VNRecognizeTextRequest on an image file without PyObjC.

    Raises RuntimeError if macOS Vision is unavailable or fails.
    """
    bridge = _get_bridge()
    if bridge is None:
        raise RuntimeError("macOS Vision ctypes bridge is unavailable")

    resolved = Path(image_path).resolve()
    pool = bridge.objc.objc_autoreleasePoolPush()
    handler = None
    request = None
    try:
        src_url = bridge.nsurl(resolved)
        if not src_url:
            raise RuntimeError(f"Could not create NSURL for {resolved}")

        handler_alloc = bridge.msg0(bridge.cls_vn_handler, bridge.sel_alloc)
        handler = (
            bridge.msg2(handler_alloc, bridge.sel_init_url_opts, src_url, None)
            if handler_alloc
            else None
        )
        if not handler:
            raise RuntimeError("Failed to initialize VNImageRequestHandler")

        req_alloc = bridge.msg0(bridge.cls_vn_text_req, bridge.sel_alloc)
        request = bridge.msg0(req_alloc, bridge.sel_init) if req_alloc else None
        if not request:
            raise RuntimeError("Failed to initialize VNRecognizeTextRequest")

        # 0 = VNRequestTextRecognitionLevelAccurate, 1 = Fast
        bridge.msg_void_long(request, bridge.sel_set_level, 0 if accurate else 1)

        if prefer_ane:
            bridge._select_neural_engine_if_supported(request)

        req_array = bridge.msg1(
            bridge.cls_nsarray, bridge.sel_array_with_obj, request
        )
        if not req_array:
            raise RuntimeError("Failed to allocate Vision request array")

        err_ptr = _c_void_p(0)
        ok = bridge.msg_perform(
            handler, bridge.sel_perform, req_array, ctypes.byref(err_ptr)
        )
        if not ok:
            detail = bridge.nserror_text(err_ptr)
            raise RuntimeError(
                f"macOS Vision OCR failed: {detail}" if detail else "macOS Vision OCR failed"
            )

        results = bridge.msg0(request, bridge.sel_results)
        if not results:
            return ""

        text_lines = []
        n_obs = int(bridge.msg_count(results, bridge.sel_count))
        for i in range(n_obs):
            obs = bridge.msg_obj_at(results, bridge.sel_obj_at, i)
            if not obs:
                continue
            candidates = bridge.msg_top_candidates(obs, bridge.sel_top_candidates, 1)
            if not candidates:
                continue
            if int(bridge.msg_count(candidates, bridge.sel_count)) < 1:
                continue
            top = bridge.msg_obj_at(candidates, bridge.sel_obj_at, 0)
            if not top:
                continue
            ns_str = bridge.msg0(top, bridge.sel_string)
            if not ns_str:
                continue
            raw = bridge.msg_cstr(ns_str, bridge.sel_utf8_str)
            if raw:
                text_lines.append(raw.decode("utf-8", errors="replace"))

        return "\n".join(text_lines)
    finally:
        if request:
            bridge.msg_void_0(request, bridge.sel_release)
        if handler:
            bridge.msg_void_0(handler, bridge.sel_release)
        bridge.objc.objc_autoreleasePoolPop(pool)
