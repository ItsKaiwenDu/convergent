import os
import subprocess
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple
from customs.run_command import CURRENT_CHILD_THREADS, run_command, run_command_output, send_to_trash, which_cached

COMPOUND_ARCHIVE_SUFFIXES = (".tar.gz", ".tar.bz2", ".tar.xz", ".tar.zst")


def archive_stem(path: Path) -> str:
    """Return archive stem, stripping compound tar suffixes like .tar.gz."""
    name = path.name
    lower_name = name.lower()
    for suffix in COMPOUND_ARCHIVE_SUFFIXES:
        if lower_name.endswith(suffix):
            return name[: -len(suffix)] or path.stem
    return path.stem


def required_dependencies(path):
    name = str(path).lower()
    if name.endswith(".zip"):
        return ["unzip"]
    if name.endswith((".rar", ".7z")):
        return [] if name.endswith(".rar") and which_cached("unrar", shutil.which) else ["sevenzip"]
    return ["tar"]


def decompress(path, output_dir=None, password=None):
    path_obj = Path(os.path.expanduser(path)).resolve()
    if not path_obj.exists():
        return False, f"Path does not exist: {path}", None

    is_default_output_dir = not output_dir
    if is_default_output_dir:
        output_dir = path_obj.parent / archive_stem(path_obj)
    else:
        output_dir = Path(os.path.expanduser(str(output_dir))).resolve()

    cwd = path_obj.parent
    
    sevenzip_exec = "7z"
    if not which_cached("7z", shutil.which) and which_cached("7zz", shutil.which):
        sevenzip_exec = "7zz"

    ext = path_obj.name.lower()
    fallback_cmd = None
    cmd_env = None

    if ext.endswith(".zip"):
        if not which_cached("unzip", shutil.which):
            return False, "Required utility 'unzip' is not installed on your system.", None
        cmd = ["unzip", "-o"]
        if password:
            cmd.append(f"-P{password}")
        else:
            cmd.extend(["-P", ""])
        cmd.extend([str(path_obj), "-d", str(output_dir)])
    elif ext.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".tar.zst", ".tzst")):
        if not which_cached("tar", shutil.which):
            return False, "Required utility 'tar' is not installed on your system.", None
        if ext.endswith(".tar.gz") or ext.endswith(".tgz"):
            std_cmd = ["tar", "-xzf", str(path_obj), "-C", str(output_dir)]
            if which_cached("pigz", shutil.which):
                cmd = ["tar", "--use-compress-program=pigz -d", "-xf", str(path_obj), "-C", str(output_dir)]
                fallback_cmd = std_cmd
            else:
                cmd = std_cmd
        elif ext.endswith(".tar.bz2") or ext.endswith(".tbz2"):
            std_cmd = ["tar", "-xjf", str(path_obj), "-C", str(output_dir)]
            bz2_tool = (
                "lbzip2" if which_cached("lbzip2", shutil.which)
                else ("pbzip2" if which_cached("pbzip2", shutil.which) else None)
            )
            if bz2_tool:
                cmd = ["tar", f"--use-compress-program={bz2_tool} -d", "-xf", str(path_obj), "-C", str(output_dir)]
                fallback_cmd = std_cmd
            else:
                cmd = std_cmd
        elif ext.endswith(".tar.xz") or ext.endswith(".txz"):
            std_cmd = ["tar", "-xJf", str(path_obj), "-C", str(output_dir)]
            if which_cached("xz", shutil.which):
                child_threads = CURRENT_CHILD_THREADS.get()
                t_flag = f"-T{child_threads}" if child_threads is not None else "-T0"
                cmd = ["tar", f"--use-compress-program=xz -d {t_flag}", "-xf", str(path_obj), "-C", str(output_dir)]
                fallback_cmd = std_cmd
            else:
                cmd = std_cmd
        elif ext.endswith(".tar.zst") or ext.endswith(".tzst"):
            child_threads = CURRENT_CHILD_THREADS.get()
            t_flag = f"-T{child_threads}" if child_threads is not None else "-T0"
            if which_cached("zstd", shutil.which):
                cmd = ["tar", f"--use-compress-program=zstd -d {t_flag}", "-xf", str(path_obj), "-C", str(output_dir)]
                fallback_cmd = ["tar", "--zstd", "-xf", str(path_obj), "-C", str(output_dir)]
            else:
                cmd = ["tar", "--zstd", "-xf", str(path_obj), "-C", str(output_dir)]
        else:
            cmd = ["tar", "-xf", str(path_obj), "-C", str(output_dir)]
    elif ext.endswith(".7z"):
        if not which_cached(sevenzip_exec, shutil.which):
            return False, "7-Zip is not installed on your system.\nTo install it, run:\n   brew install sevenzip", None
        cmd = [sevenzip_exec, "x", "-y", f"-p{password}" if password else "-p-", str(path_obj), f"-o{str(output_dir)}"]
    elif ext.endswith(".rar"):
        if which_cached("unrar", shutil.which):
            cmd = ["unrar", "x", "-o+", f"-p{password}" if password else "-p-", str(path_obj), f"{str(output_dir)}/"]
        elif which_cached(sevenzip_exec, shutil.which):
            cmd = [sevenzip_exec, "x", "-y", f"-p{password}" if password else "-p-", str(path_obj), f"-o{str(output_dir)}"]
        else:
            return False, f"Neither 'unrar' nor '{sevenzip_exec}' is installed on your system.\nTo extract RAR archives, please install 7-Zip by running:\n   brew install sevenzip", None
    else:
        return False, f"Unsupported or unknown archive format: {path_obj.name}", None

    if is_default_output_dir and (output_dir.exists() or output_dir.is_symlink()):
        if not send_to_trash(output_dir):
            if output_dir.is_symlink() or output_dir.is_file():
                output_dir.unlink()
            elif output_dir.is_dir():
                shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    if cmd_env is not None:
        success, error = run_command(cmd, cwd=cwd, env=cmd_env)
        if not success and fallback_cmd is not None:
            success, error = run_command(fallback_cmd, cwd=cwd, env=cmd_env)
    else:
        success, error = run_command(cmd, cwd=cwd)
        if not success and fallback_cmd is not None:
            success, error = run_command(fallback_cmd, cwd=cwd)
    return success, error, output_dir


def _sevenzip_exec() -> str:
    if not which_cached("7z", shutil.which) and which_cached("7zz", shutil.which):
        return "7zz"
    return "7z"


def _parse_7z_slt_members(stdout: str) -> List[Tuple[str, bool]]:
    members: List[Tuple[str, bool]] = []
    in_entries = False
    cur_path: Optional[str] = None
    cur_is_dir = False

    def _flush():
        nonlocal cur_path, cur_is_dir
        if cur_path:
            members.append((cur_path, cur_is_dir))
        cur_path = None
        cur_is_dir = False

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not in_entries:
            if line == "----------":
                in_entries = True
            continue
        if not line:
            _flush()
            continue
        if line.startswith("Path = "):
            cur_path = line[len("Path = "):]
        elif line == "Folder = +":
            cur_is_dir = True
        elif line.startswith("Attributes = ") and line[len("Attributes = "):].startswith("D"):
            cur_is_dir = True
    _flush()
    return members


def _parse_unrar_lt_members(stdout: str) -> List[Tuple[str, bool]]:
    members: List[Tuple[str, bool]] = []
    cur_path: Optional[str] = None
    cur_is_dir = False

    def _flush():
        nonlocal cur_path, cur_is_dir
        if cur_path:
            members.append((cur_path, cur_is_dir))
        cur_path = None
        cur_is_dir = False

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("Name:"):
            _flush()
            cur_path = line[len("Name:"):].strip()
        elif line.startswith("Type:") and cur_path is not None:
            cur_is_dir = line[len("Type:"):].strip().lower() == "directory"
    _flush()
    return members


def list_archive_members(path, password=None) -> Optional[List[Tuple[str, bool]]]:
    """
    Lists archive entries as (relative_path, is_dir) tuples when inspection is supported.
    Returns None if the archive format/encryption prevents member inspection.
    """
    path_obj = Path(os.path.expanduser(str(path))).resolve()
    if not path_obj.is_file():
        return None

    ext = path_obj.name.lower()
    if ext.endswith(".zip"):
        try:
            with zipfile.ZipFile(path_obj, "r") as zf:
                return [(info.filename, info.is_dir()) for info in zf.infolist()]
        except Exception:
            return None

    if ext.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".tar.zst", ".tzst")):
        try:
            with tarfile.open(path_obj, "r:*") as tf:
                return [(m.name, m.isdir()) for m in tf.getmembers()]
        except Exception:
            if ext.endswith((".tar.zst", ".tzst")) and which_cached("tar", shutil.which):
                code, stdout, _ = run_command_output(["tar", "--zstd", "-tf", str(path_obj)])
                if code == 0:
                    return [(line.rstrip("/"), line.endswith("/")) for line in stdout.splitlines() if line.strip()]
            return None

    pw_flag = f"-p{password}" if password else "-p-"
    if ext.endswith(".rar") and which_cached("unrar", shutil.which):
        code, stdout, _ = run_command_output(["unrar", "lt", pw_flag, str(path_obj)])
        if code == 0:
            return _parse_unrar_lt_members(stdout)

    sevenzip_exec = _sevenzip_exec()
    if ext.endswith((".7z", ".rar")) and which_cached(sevenzip_exec, shutil.which):
        code, stdout, _ = run_command_output([sevenzip_exec, "l", "-slt", pw_flag, str(path_obj)])
        if code == 0:
            return _parse_7z_slt_members(stdout)

    return None


def find_extraction_collisions(archive_path, dest_dir: Path, password=None) -> Tuple[Optional[List[str]], bool]:
    """
    Checks whether extracting archive_path into dest_dir would overwrite existing files.
    Returns (colliding_relative_paths, inspected_successfully).
    """
    if not (dest_dir.exists() or dest_dir.is_symlink()):
        return [], True
    if not dest_dir.is_dir():
        return [dest_dir.name], True
    if not any(dest_dir.iterdir()):
        return [], True

    members = list_archive_members(archive_path, password=password)
    if members is None:
        return None, False

    collisions: List[str] = []
    seen = set()

    def _add(rel_str: str):
        if rel_str not in seen:
            seen.add(rel_str)
            collisions.append(rel_str)

    for member_name, is_dir in members:
        parts = [p for p in member_name.replace("\\", "/").split("/") if p not in ("", ".")]
        if not parts or any(p == ".." for p in parts):
            continue
        rel = Path(*parts)
        for parent in rel.parents:
            if parent == Path("."):
                continue
            p_target = dest_dir / parent
            if (p_target.exists() or p_target.is_symlink()) and not p_target.is_dir():
                _add(str(parent))
        target = dest_dir / rel
        if is_dir:
            if (target.exists() or target.is_symlink()) and not target.is_dir():
                _add(str(rel))
        elif target.exists() or target.is_symlink():
            _add(str(rel))

    return collisions, True
