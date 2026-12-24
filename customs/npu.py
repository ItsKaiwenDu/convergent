"""Apple Neural Engine (NPU) opt-in preference and CoreML whisper.cpp helper.

Scoped strictly to Apple Silicon (darwin/arm64) workloads where ANE offload is
worthwhile:
  - OCR (modules/macos_vision.py): requests MLNeuralEngineComputeDevice when advertised.
  - STT (modules/stt.py): uses a CoreML-enabled whisper-cli + .mlmodelc encoder
    when available, falling back automatically to Metal GPU whisper-cli.

Video encoding (VideoToolbox Media Engine), image processing (CoreImage/Metal),
and CPU tools (audio/PDF/docs/archives) are intentionally unaffected.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CONFIG_FILE = Path.home() / ".convergent_config.json"
COREML_WHISPER_DIR = Path.home() / ".local" / "share" / "convergent" / "whisper-coreml"
COREML_WHISPER_BIN = COREML_WHISPER_DIR / "build" / "bin" / "whisper-cli"
COREML_MARKER_FILE = COREML_WHISPER_DIR / ".coreml_enabled"
WHISPER_CPP_REPO_URL = "https://github.com/ggml-org/whisper.cpp.git"
WHISPER_CPP_TAG = "v1.9.6"

MODELS_DIR = Path.home() / ".cache" / "convergent" / "models"


def is_apple_silicon() -> bool:
    """Return True only on Apple Silicon Macs (darwin arm64)."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def load_config(config_file: Optional[Path] = None) -> Dict:
    """Read persistent user preferences from ~/.convergent_config.json."""
    target = Path(config_file) if config_file is not None else CONFIG_FILE
    if not target.is_file():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_config(config: Dict, config_file: Optional[Path] = None) -> None:
    """Atomically write persistent user preferences to ~/.convergent_config.json."""
    target = Path(config_file) if config_file is not None else CONFIG_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(str(tmp_file), str(target))
    except Exception:
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass
        raise


def get_npu_enabled(config_file: Optional[Path] = None) -> bool:
    """Return True iff running on Apple Silicon and the user enabled NPU mode."""
    if not is_apple_silicon():
        return False
    return bool(load_config(config_file).get("npu", False))


def set_npu_enabled(enabled: bool, config_file: Optional[Path] = None) -> Dict:
    """Persist the NPU preference (default off; Apple Silicon only to enable)."""
    if enabled and not is_apple_silicon():
        raise RuntimeError(
            "NPU (Apple Neural Engine) mode is only available on Apple Silicon MacBooks."
        )
    cfg = load_config(config_file)
    cfg["npu"] = bool(enabled)
    save_config(cfg, config_file)
    return cfg


def _linked_against_coreml(path: Path) -> bool:
    """Return True if otool reports CoreML.framework linkage for a Mach-O binary."""
    if sys.platform != "darwin" or not shutil.which("otool"):
        return False
    try:
        res = subprocess.run(
            ["otool", "-L", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return res.returncode == 0 and "CoreML.framework" in (res.stdout or "")
    except (OSError, subprocess.SubprocessError):
        return False


def _binary_or_sibling_linked_coreml(binary_path: Path) -> bool:
    """Check whether binary_path or its sibling/build libwhisper*.dylib links CoreML."""
    if _linked_against_coreml(binary_path):
        return True

    # whisper.cpp v1.9+ places libwhisper.coreml.dylib and libwhisper*.dylib in build/bin/;
    # older layouts place them in build/src/ or build/lib/.
    build_root = binary_path.parent.parent
    lib_candidates: List[Path] = []
    for search_dir in (binary_path.parent, build_root / "src", build_root / "lib"):
        if search_dir.is_dir():
            lib_candidates.extend(search_dir.glob("libwhisper*.dylib"))
    return any(_linked_against_coreml(lib) for lib in lib_candidates)


def binary_supports_coreml(binary_path: Path) -> bool:
    """Check whether a whisper-cli binary is executable and built with CoreML."""
    candidate = Path(binary_path)
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        return False

    # Fast path for Convergent's managed CoreML build marker.
    try:
        if candidate.resolve() == COREML_WHISPER_BIN.resolve() and COREML_MARKER_FILE.is_file():
            return True
    except OSError:
        pass

    return _binary_or_sibling_linked_coreml(candidate)


def find_coreml_whisper_binary() -> Optional[str]:
    """Return path to a CoreML-enabled whisper-cli binary, or None if unavailable."""
    if not is_apple_silicon():
        return None
    if COREML_WHISPER_BIN.is_file() and binary_supports_coreml(COREML_WHISPER_BIN):
        return str(COREML_WHISPER_BIN)
    return None


def check_coreml_build_prereqs() -> List[str]:
    """Return missing prerequisites required to build CoreML-enabled whisper.cpp."""
    missing: List[str] = []
    if not shutil.which("git"):
        missing.append("git")
    if not shutil.which("cmake"):
        missing.append("cmake (brew install cmake)")
    if sys.platform == "darwin":
        xcode_ok = False
        if shutil.which("xcode-select"):
            try:
                res = subprocess.run(
                    ["xcode-select", "-p"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                xcode_ok = res.returncode == 0
            except (OSError, subprocess.SubprocessError):
                xcode_ok = False
        if not xcode_ok:
            missing.append("Xcode Command Line Tools (xcode-select --install)")
    return missing


def build_coreml_whisper(
    install_dir: Optional[Path] = None,
    ref: str = WHISPER_CPP_TAG,
) -> Tuple[bool, str]:
    """Clone and compile whisper.cpp with CoreML (ANE) + Metal enabled."""
    if not is_apple_silicon():
        return False, "CoreML whisper.cpp builds are only supported on Apple Silicon MacBooks."

    missing = check_coreml_build_prereqs()
    if missing:
        return False, "Missing build prerequisites: " + ", ".join(missing)

    target_dir = Path(install_dir) if install_dir is not None else COREML_WHISPER_DIR
    bin_path = target_dir / "build" / "bin" / "whisper-cli"
    marker_path = target_dir / ".coreml_enabled"
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    try:
        if not (target_dir / ".git").is_dir():
            if target_dir.exists():
                shutil.rmtree(target_dir)
            clone_cmd = [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                ref,
                WHISPER_CPP_REPO_URL,
                str(target_dir),
            ]
            res = subprocess.run(clone_cmd)
            if res.returncode != 0:
                return False, f"git clone failed (exit {res.returncode})"

        cfg_cmd = [
            "cmake",
            "-B",
            "build",
            "-DWHISPER_COREML=ON",
            "-DGGML_METAL=ON",
        ]
        res = subprocess.run(cfg_cmd, cwd=str(target_dir))
        if res.returncode != 0:
            return False, f"cmake configure failed (exit {res.returncode})"

        build_cmd = [
            "cmake",
            "--build",
            "build",
            "-j",
            "--config",
            "Release",
        ]
        res = subprocess.run(build_cmd, cwd=str(target_dir))
        if res.returncode != 0:
            return False, f"cmake build failed (exit {res.returncode})"

        if not bin_path.is_file() or not os.access(bin_path, os.X_OK):
            return False, f"Build finished, but whisper-cli was not found at {bin_path}"

        if not _binary_or_sibling_linked_coreml(bin_path):
            return False, "Built whisper-cli does not appear to be linked against CoreML.framework."

        marker_path.write_text(f"{ref}\n", encoding="utf-8")
        return True, str(bin_path)
    except OSError as exc:
        return False, str(exc)


def list_cached_coreml_encoders(models_dir: Optional[Path] = None) -> List[str]:
    """Return sorted names of cached *.mlmodelc encoder bundles."""
    root = Path(models_dir) if models_dir is not None else MODELS_DIR
    if not root.is_dir():
        return []
    return sorted(
        p.name for p in root.iterdir() if p.is_dir() and p.name.endswith("-encoder.mlmodelc")
    )


def get_npu_status(config_file: Optional[Path] = None) -> Dict:
    """Return a structured status snapshot for Apple Neural Engine support."""
    apple_silicon = is_apple_silicon()
    vision_available = False
    vision_ane_advertised = False
    if sys.platform == "darwin":
        try:
            from modules import macos_vision

            vision_available = macos_vision.is_available()
            vision_ane_advertised = macos_vision.has_neural_engine_device()
        except Exception:
            pass

    coreml_bin = find_coreml_whisper_binary() if apple_silicon else None
    target_cfg = Path(config_file) if config_file is not None else CONFIG_FILE
    return {
        "apple_silicon": apple_silicon,
        "npu_enabled": get_npu_enabled(config_file),
        "vision_bridge_available": vision_available,
        "vision_ane_advertised": vision_ane_advertised,
        "coreml_whisper_binary": coreml_bin,
        "coreml_whisper_ready": bool(coreml_bin),
        "coreml_build_missing": check_coreml_build_prereqs() if apple_silicon else [],
        "cached_coreml_encoders": list_cached_coreml_encoders(),
        "config_file": str(target_cfg),
    }


def _print_status(status: Dict) -> None:
    state = "ON" if status["npu_enabled"] else "OFF"
    arch = "Apple Silicon (arm64)" if status["apple_silicon"] else f"{sys.platform}/{platform.machine()} (unsupported)"
    print(f"NPU (Apple Neural Engine) mode: {state}")
    print(f"Platform: {arch}")
    print(f"Config:   {status['config_file']}")
    print("Affected workloads when ON:")
    vision_label = "available (ctypes, zero PyObjC)" if status["vision_bridge_available"] else "unavailable"
    print(f"  - OCR (Apple Vision): {vision_label}")
    if status["coreml_whisper_ready"]:
        print(f"  - STT (whisper.cpp CoreML encoder): ready ({status['coreml_whisper_binary']})")
    else:
        print("  - STT (whisper.cpp CoreML encoder): not built (falls back to Metal GPU)")
    if status["cached_coreml_encoders"]:
        print("  - Cached CoreML encoders: " + ", ".join(status["cached_coreml_encoders"]))
    print("Unchanged workloads (already optimal):")
    print("  - Video: Apple Media Engine (VideoToolbox)")
    print("  - Images: CoreImage (Metal) / ImageIO")
    print("  - Audio, PDF, Docs, Archives: CPU")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="make npu",
        description="Toggle Apple Neural Engine (NPU) mode on Apple Silicon MacBooks.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="status",
        help="Action: on, off, or status (default: status).",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build CoreML-enabled whisper-cli when enabling NPU mode.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip confirmation prompt when building CoreML whisper-cli.",
    )
    args = parser.parse_args(argv)
    action = (args.action or "status").lower().strip()

    if action not in ("on", "off", "status"):
        print(
            f"Invalid argument '{args.action}'. Usage: make npu [on|off]",
            file=sys.stderr,
        )
        return 1

    if action == "status":
        _print_status(get_npu_status())
        return 0

    if action == "off":
        set_npu_enabled(False)
        print("NPU mode set to OFF. STT uses Metal GPU; OCR uses macOS default Vision placement.")
        print("Note: any cached CoreML encoders or binaries are kept (run 'make reset' to remove them).")
        return 0

    # action == "on"
    try:
        set_npu_enabled(True)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    status = get_npu_status()
    print("NPU mode set to ON (OCR prefers ANE; STT uses CoreML encoder when ready, else Metal GPU).")
    if status["coreml_whisper_ready"]:
        _print_status(status)
        return 0

    missing = status["coreml_build_missing"]
    if missing:
        print("CoreML whisper-cli is not built yet. Missing prerequisites: " + ", ".join(missing))
        print("STT will continue using Metal GPU until prerequisites are installed and you run:")
        print("  python3 -m customs.npu on --build")
        return 0

    should_build = args.build
    if not should_build and sys.stdin.isatty() and not args.yes:
        print(
            f"\nHomebrew's whisper-cpp does not include CoreML. "
            f"Build whisper.cpp ({WHISPER_CPP_TAG}) with CoreML into {COREML_WHISPER_DIR}?"
        )
        try:
            ans = input("Build now? [y/N]: ").strip().lower()
        except EOFError:
            ans = ""
        should_build = ans in ("y", "yes")
    elif args.yes:
        should_build = True

    if should_build:
        print(f"Building CoreML-enabled whisper.cpp ({WHISPER_CPP_TAG})...")
        ok, detail = build_coreml_whisper()
        if not ok:
            print(f"CoreML build failed: {detail}", file=sys.stderr)
            print("NPU mode remains ON for OCR; STT will fall back to Metal GPU.")
            return 1
        print(f"✓ CoreML whisper-cli ready at {detail}")
        print(
            "Companion .mlmodelc encoders (~15 MB to ~1.2 GB) download on demand "
            "during STT runs (with --install-deps or interactive confirmation)."
        )
    else:
        print(
            "Skipped CoreML whisper-cli build. STT will keep using Metal GPU until you run:\n"
            "  python3 -m customs.npu on --build"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
