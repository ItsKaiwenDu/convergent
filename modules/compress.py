import os
import uuid
import subprocess
import shutil
from pathlib import Path
from customs.run_command import run_command, send_to_trash, which_cached

from customs.console import console

def _normalize_format_choice(format_choice):
    fmt = str(format_choice or "").strip().upper().lstrip(".")
    return {"TGZ": "TAR.GZ", "TBZ2": "TAR.BZ2", "TXZ": "TAR.XZ", "TZST": "TAR.ZST"}.get(fmt, fmt)


def required_dependencies(format_choice):
    fmt = _normalize_format_choice(format_choice)
    if fmt.startswith("TAR"):
        return ["tar"]
    return {"ZIP": ["zip"], "7Z": ["sevenzip"], "RAR": ["rar"]}.get(fmt, [])


def compress(paths, output_name, format_choice, password=None, output_dir=None, overwrite=True):
    format_choice = _normalize_format_choice(format_choice)
    if isinstance(paths, str):
        paths = [paths]
        
    path_objs = [Path(os.path.expanduser(p)).resolve() for p in paths]
    valid_paths = [p for p in path_objs if p.exists()]
    
    if not valid_paths:
        return False, "No valid paths provided for compression.", None
    
    if password and format_choice.startswith("TAR"):
        return False, "TAR archives do not support password encryption. Use ZIP or 7Z for password-protected archives.", None

    if format_choice == "ZIP" and not output_name.lower().endswith(".zip"):
        output_name += ".zip"
    elif format_choice == "TAR" and not output_name.lower().endswith(".tar"):
        output_name += ".tar"
    elif format_choice == "TAR.GZ" and not (output_name.lower().endswith(".tar.gz") or output_name.lower().endswith(".tgz")):
        output_name += ".tar.gz"
    elif format_choice == "TAR.BZ2" and not (output_name.lower().endswith(".tar.bz2") or output_name.lower().endswith(".tbz2")):
        output_name += ".tar.bz2"
    elif format_choice == "TAR.XZ" and not (output_name.lower().endswith(".tar.xz") or output_name.lower().endswith(".txz")):
        output_name += ".tar.xz"
    elif format_choice == "TAR.ZST" and not (output_name.lower().endswith(".tar.zst") or output_name.lower().endswith(".tzst")):
        output_name += ".tar.zst"
    elif format_choice == "7Z" and not output_name.lower().endswith(".7z"):
        output_name += ".7z"
    elif format_choice == "RAR" and not output_name.lower().endswith(".rar"):
        output_name += ".rar"
        
    out_name_path = Path(os.path.expanduser(str(output_name)))
    if out_name_path.is_absolute() or out_name_path.parent != Path("."):
        output_path = out_name_path
    elif output_dir:
        dest_dir = Path(os.path.expanduser(str(output_dir))).resolve()
        output_path = dest_dir / output_name
    else:
        output_path = valid_paths[0].parent / output_name

    output_path = output_path.resolve()
    for p in valid_paths:
        p_res = p.resolve()
        if p_res == output_path:
            return False, "Output archive cannot be one of input files to compress.", None
        if p.is_dir() and output_path.is_relative_to(p_res):
            return False, f"Output archive '{output_path.name}' cannot be placed inside source directory '{p.name}' being compressed.", None

    if not overwrite and (output_path.exists() or output_path.is_symlink()):
        return False, f"Destination already exists: {output_path}. Choose another output path or set overwrite=True.", None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = output_path.parent / f".tmp_{uuid.uuid4().hex[:8]}_{output_path.name}"
    
    staging_temp_dir = None
    try:
        try:
            common_root = Path(os.path.commonpath([p.parent.resolve() for p in valid_paths]))
            if common_root != Path(common_root.anchor):
                cwd = common_root
                rel_paths = [f"./{p.resolve().relative_to(cwd)}" for p in valid_paths]
            else:
                raise ValueError("Common root is root directory")
        except Exception:
            import tempfile
            staging_temp_dir = tempfile.TemporaryDirectory()
            staging_path = Path(staging_temp_dir.name)
            cwd = staging_path
            rel_paths = []
            used_names = set()
            for p in valid_paths:
                target_name = p.name
                if target_name in used_names:
                    counter = 1
                    while f"{p.stem}_{counter}{p.suffix}" in used_names:
                        counter += 1
                    target_name = f"{p.stem}_{counter}{p.suffix}"
                used_names.add(target_name)
                staged_dest = staging_path / target_name
                if p.is_dir():
                    shutil.copytree(p, staged_dest)
                else:
                    try:
                        os.link(p, staged_dest)
                    except Exception:
                        shutil.copy2(p, staged_dest)
                rel_paths.append(f"./{target_name}")
        
        sevenzip_exec = "7z"
        if not which_cached("7z", shutil.which) and which_cached("7zz", shutil.which):
            sevenzip_exec = "7zz"

        required_exec = {
            "ZIP": "zip",
            "TAR": "tar",
            "TAR.GZ": "tar",
            "TAR.BZ2": "tar",
            "TAR.XZ": "tar",
            "TAR.ZST": "tar",
            "7Z": sevenzip_exec,
            "RAR": "rar",
        }.get(format_choice)

        if required_exec:
            if not which_cached(required_exec, shutil.which):
                if format_choice == "7Z":
                    return False, "7-Zip is not installed on your system.\nTo install it, run:\n   brew install sevenzip", None
                elif required_exec == "rar":
                    return False, "RAR archiver is not installed on your system.\nTo install it, run:\n   brew install --cask rar\nOr download it from: https://www.rarlab.com/download.htm", None
                else:
                    return False, f"Required utility '{required_exec}' is not installed on your system.", None

        fallback_cmd = None
        tar_extra_env = {}

        if format_choice == "ZIP":
            if password:
                cmd = ["zip", "-P", password, "-r", str(tmp_output)] + rel_paths
            else:
                cmd = ["zip", "-r", str(tmp_output)] + rel_paths
        elif format_choice == "TAR":
            cmd = ["tar", "-cf", str(tmp_output), "--"] + rel_paths
        elif format_choice == "TAR.GZ":
            std_cmd = ["tar", "-czf", str(tmp_output), "--"] + rel_paths
            if which_cached("pigz", shutil.which):
                cmd = ["tar", "--use-compress-program=pigz", "-cf", str(tmp_output), "--"] + rel_paths
                fallback_cmd = std_cmd
            else:
                cmd = std_cmd
        elif format_choice == "TAR.BZ2":
            std_cmd = ["tar", "-cjf", str(tmp_output), "--"] + rel_paths
            bz2_tool = (
                "lbzip2" if which_cached("lbzip2", shutil.which)
                else ("pbzip2" if which_cached("pbzip2", shutil.which) else None)
            )
            if bz2_tool:
                cmd = ["tar", f"--use-compress-program={bz2_tool}", "-cf", str(tmp_output), "--"] + rel_paths
                fallback_cmd = std_cmd
            else:
                cmd = std_cmd
        elif format_choice == "TAR.XZ":
            std_cmd = ["tar", "-cJf", str(tmp_output), "--"] + rel_paths
            if which_cached("xz", shutil.which):
                # Pass -T0 explicitly: bsdtar strips env vars (XZ_OPT) when spawning compress programs
                cmd = ["tar", "--use-compress-program=xz -T0", "-cf", str(tmp_output), "--"] + rel_paths
                fallback_cmd = std_cmd
            else:
                cmd = std_cmd
        elif format_choice == "TAR.ZST":
            std_cmd = ["tar", "--zstd", "-cf", str(tmp_output), "--"] + rel_paths
            if which_cached("zstd", shutil.which):
                # Pass -T0 explicitly: bsdtar strips ZSTD_NBTHREADS, and zstd 1.5.7 treats ZSTD_NBTHREADS=0 as ~1 thread
                cmd = ["tar", "--use-compress-program=zstd -T0", "-cf", str(tmp_output), "--"] + rel_paths
                fallback_cmd = std_cmd
            else:
                cmd = std_cmd
        elif format_choice == "7Z":
            cmd = [sevenzip_exec, "a", "-spf", str(tmp_output), "--"] + rel_paths
            if password:
                cmd.insert(2, f"-p{password}")
        elif format_choice == "RAR":
            cmd = ["rar", "a", "-ol", str(tmp_output)] + rel_paths
            if password:
                cmd.insert(2, f"-p{password}")
        else:
            return False, f"Unsupported format: {format_choice}", None

        if format_choice.startswith("TAR"):
            tar_env = os.environ.copy()
            tar_env["COPYFILE_DISABLE"] = "1"
            for env_k, env_v in tar_extra_env.items():
                tar_env.setdefault(env_k, env_v)
            success, error = run_command(cmd, cwd=cwd, env=tar_env)
            if not (success and tmp_output.exists()) and fallback_cmd is not None:
                if tmp_output.exists():
                    try:
                        tmp_output.unlink()
                    except Exception:
                        pass
                success, error = run_command(fallback_cmd, cwd=cwd, env=tar_env)
        else:
            success, error = run_command(cmd, cwd=cwd)
        if success and tmp_output.exists():
            try:
                shutil.move(str(tmp_output), str(output_path))
                return True, "", output_path
            except Exception as e:
                if tmp_output.exists():
                    try:
                        tmp_output.unlink()
                    except Exception:
                        pass
                return False, str(e), None
        else:
            if tmp_output.exists():
                try:
                    tmp_output.unlink()
                except Exception:
                    pass
            return False, error or "Compression failed", None
    finally:
        if staging_temp_dir:
            staging_temp_dir.cleanup()
