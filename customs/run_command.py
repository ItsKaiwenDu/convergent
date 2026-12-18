import os
import sys
import shutil
import subprocess
import threading
import contextvars
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

CURRENT_REQUEST_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("CURRENT_REQUEST_ID", default=None)
CURRENT_CANCEL_EVENT: contextvars.ContextVar[Optional[threading.Event]] = contextvars.ContextVar("CURRENT_CANCEL_EVENT", default=None)
CURRENT_CHILD_THREADS: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar("CURRENT_CHILD_THREADS", default=None)
LAST_COMMAND_STDERR: contextvars.ContextVar[str] = contextvars.ContextVar("LAST_COMMAND_STDERR", default="")
LAST_COMMAND_STDOUT: contextvars.ContextVar[str] = contextvars.ContextVar("LAST_COMMAND_STDOUT", default="")

_ORIG_SHUTIL_WHICH = shutil.which
_WHICH_CACHE: Dict[Tuple[str, str], Optional[str]] = {}
_WHICH_LOCK = threading.Lock()


def compute_child_thread_limit(jobs: int) -> Optional[int]:
    """
    Computes per-child thread cap when running multiple batch workers concurrently
    so multi-threaded subprocesses (FFmpeg, ImageMagick, Tesseract, Whisper) do not
    oversubscribe CPU cores. Returns None for single-worker runs.
    """
    if not jobs or jobs <= 1:
        return None
    return max(1, (os.cpu_count() or 4) // jobs)


def apply_ffmpeg_thread_limit(cmd: List[str]) -> List[str]:
    """
    Injects `-threads <t>` into an ffmpeg command when CURRENT_CHILD_THREADS is set
    and `-threads` is not already present. Returns cmd unchanged when no cap is active.
    """
    child_threads = CURRENT_CHILD_THREADS.get()
    if child_threads is None or not cmd or "-threads" in cmd:
        return cmd
    result = list(cmd)
    insert_at = max(1, len(result) - 1)
    try:
        last_i = len(result) - 1 - result[::-1].index("-i")
        search_start = min(last_i + 2, len(result) - 1)
    except ValueError:
        search_start = 1
    for idx in range(search_start, len(result) - 1):
        if result[idx] in ("-c", "-c:v", "-c:a", "-acodec", "-vcodec", "-filter_complex", "-vf"):
            insert_at = idx
            break
    result[insert_at:insert_at] = ["-threads", str(child_threads)]
    return result


def which_cached(cmd: str, which_fn=None) -> Optional[str]:
    """
    Cached wrapper around shutil.which keyed by (cmd, PATH).
    Automatically bypasses the cache if shutil.which (or the caller's which_fn)
    has been mocked/patched so unit tests continue to work transparently.
    """
    if (which_fn is not None and which_fn is not _ORIG_SHUTIL_WHICH) or (shutil.which is not _ORIG_SHUTIL_WHICH):
        return (which_fn or shutil.which)(cmd)
    key = (cmd, os.environ.get("PATH", ""))
    with _WHICH_LOCK:
        if key in _WHICH_CACHE:
            return _WHICH_CACHE[key]
    found = _ORIG_SHUTIL_WHICH(cmd)
    with _WHICH_LOCK:
        _WHICH_CACHE[key] = found
    return found


def clear_which_cache():
    """Clears the cached shutil.which lookup table."""
    with _WHICH_LOCK:
        _WHICH_CACHE.clear()


def get_last_command_stderr() -> str:
    """Returns stderr from most recently completed run_command in this context."""
    return LAST_COMMAND_STDERR.get()


def get_last_command_stdout() -> str:
    """Returns stdout from most recently completed run_command in this context."""
    return LAST_COMMAND_STDOUT.get()


_ACTIVE_PROCESSES = set()
_REQUEST_PROCESSES = defaultdict(set)
_PROCESSES_LOCK = threading.Lock()


def set_request_context(request_id: Optional[str] = None, cancel_event: Optional[threading.Event] = None):
    """Sets current request context variables."""
    CURRENT_REQUEST_ID.set(request_id)
    CURRENT_CANCEL_EVENT.set(cancel_event)


def is_current_request_cancelled() -> bool:
    """Checks whether active request has been cancelled."""
    evt = CURRENT_CANCEL_EVENT.get()
    return evt.is_set() if evt is not None else False


def terminate_active_processes(request_id: Optional[str] = None):
    """
    Terminates and kills child processes spawned by run_command.
    If request_id is provided, only terminates processes belonging to that request.
    Otherwise, terminates all active processes.
    """
    with _PROCESSES_LOCK:
        if request_id is not None:
            procs = list(_REQUEST_PROCESSES.get(request_id, []))
        else:
            procs = list(_ACTIVE_PROCESSES)

    for p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    for p in procs:
        try:
            p.kill()
        except Exception:
            pass


def _execute_subprocess(cmd, cwd=None, timeout: Optional[float] = None, env=None) -> Tuple[int, str, str]:
    """Runs a subprocess tracked in the active process registry with optional timeout."""
    if is_current_request_cancelled():
        return -1, "", "Operation cancelled."

    child_threads = CURRENT_CHILD_THREADS.get()
    if child_threads is not None and cmd:
        prog = os.path.basename(str(cmd[0])).lower()
        thread_env_key = None
        if prog in ("magick", "convert"):
            thread_env_key = "MAGICK_THREAD_LIMIT"
        elif prog == "tesseract":
            thread_env_key = "OMP_THREAD_LIMIT"
        if thread_env_key:
            if env is None:
                if thread_env_key not in os.environ:
                    env = os.environ.copy()
                    env[thread_env_key] = str(child_threads)
            elif thread_env_key not in env:
                env = dict(env)
                env[thread_env_key] = str(child_threads)

    req_id = CURRENT_REQUEST_ID.get()
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            errors="replace",
            cwd=cwd,
            env=env,
        )
        with _PROCESSES_LOCK:
            _ACTIVE_PROCESSES.add(proc)
            if req_id:
                _REQUEST_PROCESSES[req_id].add(proc)
        try:
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return -1, "", f"Command timed out after {timeout}s: {cmd[0]}"
        finally:
            with _PROCESSES_LOCK:
                _ACTIVE_PROCESSES.discard(proc)
                if req_id and req_id in _REQUEST_PROCESSES:
                    _REQUEST_PROCESSES[req_id].discard(proc)
                    if not _REQUEST_PROCESSES[req_id]:
                        _REQUEST_PROCESSES.pop(req_id, None)

        if is_current_request_cancelled():
            return -1, "", "Operation cancelled."

        LAST_COMMAND_STDERR.set(stderr.strip() if stderr else "")
        LAST_COMMAND_STDOUT.set(stdout.strip() if stdout else "")
        return proc.returncode, stdout or "", stderr or ""
    except FileNotFoundError:
        return 127, "", f"Command not found: {cmd[0]}"
    except Exception as e:
        return -1, "", str(e)


def run_command(cmd, cwd=None, timeout: Optional[float] = None, env=None):
    """
    Unified command execution utility.
    
    Args:
        cmd (list): The command to run as a list of strings.
        cwd (str, optional): The working directory to run command in.
        timeout (float, optional): Timeout in seconds before terminating the process.
        env (dict, optional): Environment variables for the subprocess.
        
    Returns:
        tuple: (success (bool), error_message (str))
    """
    returncode, stdout, stderr = _execute_subprocess(cmd, cwd=cwd, timeout=timeout, env=env)
    if returncode == 0:
        return True, ""

    err_msg = stderr.strip() or stdout.strip()
    if returncode < 0 and returncode != -1:
        signal_desc = f"Process terminated by signal {-returncode}"
        err_msg = f"{signal_desc}: {err_msg}" if err_msg else signal_desc
    elif not err_msg:
        err_msg = f"Process exited with code {returncode}"
    if len(err_msg) > 1500:
        err_msg = err_msg[-1500:]
    return False, err_msg


def run_command_output(cmd, cwd=None, timeout: Optional[float] = None, env=None) -> Tuple[int, str, str]:
    """
    Unified command execution utility returning (returncode, stdout, stderr).
    Tracked by active processes registry and request context.
    """
    return _execute_subprocess(cmd, cwd=cwd, timeout=timeout, env=env)


def send_to_trash(path):
    """
    Moves a file or directory to macOS/Linux Trash using platform-specific commands.
    On macOS: uses `trash` CLI or AppleScript Finder integration.
    On Linux: uses `gio trash` or `trash-put` (trash-cli package).
    
    Args:
        path (str or Path): The path to file or directory to move to Trash.
        
    Returns:
        bool: True if successfully trashed, not on macOS/Linux, or did not exist. False otherwise.
    """
    try:
        path = Path(os.path.expanduser(path)).resolve()
    except Exception:
        return False
        
    if not (path.exists() or path.is_symlink()):
        return True

    def _notify_trash():
        try:
            from customs.console import console
            console.print(f"[dim]Moved to Trash: {path.name}[/dim]")
        except Exception:
            pass

    if sys.platform == "darwin":
        # Attempt using `trash` CLI utility
        try:
            result = subprocess.run(["trash", str(path)], capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=2.0)
            if result.returncode == 0:
                _notify_trash()
                return True
        except FileNotFoundError:
            pass
        except Exception:
            pass
            
        # Fallback to AppleScript Finder delete only if not running headless / MCP request
        is_headless = (
            CURRENT_REQUEST_ID.get() is not None
            or os.environ.get("CONVERGENT_HEADLESS") == "1"
            or not sys.stdin.isatty()
        )
        if not is_headless:
            try:
                escaped_path = str(path).replace('\\', '\\\\').replace('"', '\\"')
                applescript = f'tell application "Finder" to delete POSIX file "{escaped_path}"'
                result = subprocess.run(["osascript", "-e", applescript], capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=2.0)
                if result.returncode == 0:
                    _notify_trash()
                    return True
            except Exception:
                pass
            
        return False

    elif sys.platform.startswith("linux"):
        # Attempt using `gio trash`
        try:
            result = subprocess.run(["gio", "trash", str(path)], capture_output=True, stdin=subprocess.DEVNULL, text=True)
            if result.returncode == 0:
                _notify_trash()
                return True
        except FileNotFoundError:
            pass
        except Exception:
            pass

        # Fallback to `trash-put` from trash-cli
        try:
            result = subprocess.run(["trash-put", str(path)], capture_output=True, stdin=subprocess.DEVNULL, text=True)
            if result.returncode == 0:
                _notify_trash()
                return True
        except FileNotFoundError:
            pass
        except Exception:
            pass

        # Warning when both fail on Linux
        try:
            from customs.console import console
            console.print(f"[yellow]⚠ Warning: Could not trash '{path.name}'. Make sure 'trash-cli' or 'gio' is installed.[/yellow]")
        except Exception:
            pass
        return False

    return True


def send_many_to_trash(paths: Iterable) -> Dict[Path, bool]:
    """
    Moves multiple files/directories to Trash in batched CLI calls (`trash`,
    `gio trash`, or `trash-put`), falling back per-file via send_to_trash if
    the batch command is unavailable or fails.

    Returns a dict mapping each input Path (as expanded Path) to bool success.
    """
    raw_list = [Path(os.path.expanduser(p)) for p in paths]
    results: Dict[Path, bool] = {}
    existing: List[Tuple[Path, Path]] = []

    for orig in raw_list:
        try:
            resolved = orig.resolve()
        except Exception:
            results[orig] = False
            continue
        if not (resolved.exists() or resolved.is_symlink()):
            results[orig] = True
        else:
            existing.append((orig, resolved))

    if not existing:
        return results

    if len(existing) == 1:
        orig, resolved = existing[0]
        results[orig] = send_to_trash(resolved)
        return results

    def _notify_batch(chunk_pairs):
        try:
            from customs.console import console
            if len(chunk_pairs) <= 3:
                for _, rp in chunk_pairs:
                    console.print(f"[dim]Moved to Trash: {rp.name}[/dim]")
            else:
                console.print(f"[dim]Moved {len(chunk_pairs)} items to Trash[/dim]")
        except Exception:
            pass

    chunk_size = 100
    batch_cmd_prefix = None
    if sys.platform == "darwin":
        if which_cached("trash", shutil.which):
            batch_cmd_prefix = ["trash"]
    elif sys.platform.startswith("linux"):
        if which_cached("gio", shutil.which):
            batch_cmd_prefix = ["gio", "trash"]
        elif which_cached("trash-put", shutil.which):
            batch_cmd_prefix = ["trash-put"]
    else:
        for orig, _ in existing:
            results[orig] = True
        return results

    if batch_cmd_prefix:
        for i in range(0, len(existing), chunk_size):
            chunk = existing[i : i + chunk_size]
            cmd = batch_cmd_prefix + [str(rp) for _, rp in chunk]
            timeout_s = max(5.0, 0.2 * len(chunk)) if sys.platform == "darwin" else None
            batch_ok = False
            try:
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    timeout=timeout_s,
                )
                if res.returncode == 0:
                    batch_ok = True
            except Exception:
                batch_ok = False

            if batch_ok:
                _notify_batch(chunk)
                for orig, _ in chunk:
                    results[orig] = True
            else:
                for orig, rp in chunk:
                    results[orig] = send_to_trash(rp)
    else:
        for orig, rp in existing:
            results[orig] = send_to_trash(rp)

    return results
