import sys
import os
import shlex
import select
from contextlib import contextmanager
from pathlib import Path

try:
    import tty
    import termios
    HAS_TERMIOS = True
except ImportError:
    tty = None
    termios = None
    HAS_TERMIOS = False

class MockConsole:
    def __init__(self, stderr=False):
        self.file = sys.stderr if stderr else sys.stdout

    def print(self, *args, **kwargs):
        import re
        msg = " ".join(map(str, args))
        msg = re.sub(r"\[.*?\]", "", msg)
        file_dest = kwargs.get('file', self.file)
        if 'end' in kwargs:
            print(msg, end=kwargs['end'], file=file_dest)
        else:
            print(msg, file=file_dest)
            
    def rule(self, title):
        file_dest = self.file
        print(f"\n{'='*20} {title} {'='*20}", file=file_dest)

try:
    from rich.console import Console
    from rich.progress import (
        Progress,
        SpinnerColumn,
        TextColumn,
        BarColumn,
        TaskProgressColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
    HAS_RICH = True
    console = Console(highlight=False)
except ImportError:
    Console = None
    Progress = None
    HAS_RICH = False
    console = MockConsole()


class _NoOpProgress:
    """Fallback progress interface when Rich is unavailable or output is non-interactive/headless."""
    def __init__(self, console_obj):
        self.console = console_obj

    def add_task(self, description, total=None, **kwargs):
        return 0

    def update(self, task_id, **kwargs):
        pass

    def advance(self, task_id, advance=1):
        pass


@contextmanager
def create_progress(console_obj=None, enabled=True, show_remaining=True):
    """Context manager yielding a Rich Progress bar or a no-op stub.

    Automatically disables the live progress bar in headless/MCP contexts or when
    `console_obj` is not a real Rich Console (e.g., MockConsole or MagicMock in tests).
    """
    con = console_obj if console_obj is not None else console
    if not enabled or not HAS_RICH or Console is None or not isinstance(con, Console):
        yield _NoOpProgress(con)
        return

    if os.environ.get("CONVERGENT_HEADLESS") == "1":
        yield _NoOpProgress(con)
        return

    try:
        from customs.run_command import CURRENT_REQUEST_ID
        if CURRENT_REQUEST_ID.get() is not None:
            yield _NoOpProgress(con)
            return
    except Exception:
        pass

    columns = [
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
    ]
    if show_remaining:
        columns.append(TimeRemainingColumn())

    with Progress(*columns, console=con) as progress:
        yield progress

def set_stderr_mode(enabled=True):
    global console
    if enabled:
        if isinstance(console, MockConsole):
            console.file = sys.stderr
        else:
            console.file = sys.stderr
    else:
        if isinstance(console, MockConsole):
            console.file = sys.stdout
        else:
            console.file = sys.stdout

def get_input(prompt):
    try:
        if isinstance(console, MockConsole):
            import re
            clean_prompt = re.sub(r"\[.*?\]", "", prompt)
            return input(clean_prompt).strip()
        else:
            return console.input(prompt).strip()
    except EOFError:
        return ""

def get_password(prompt="", mask="*", console_obj=None):
    """Read a password without echoing plaintext, displaying mask characters instead.

    Reads directly from stdin in raw terminal mode (bypassing readline and shell
    history) so the plaintext password never appears on screen or in Terminal history.
    """
    con = console_obj or console
    out_file = getattr(con, "file", sys.stdout)
    if prompt:
        con.print(prompt, end="")
        try:
            out_file.flush()
        except Exception:
            pass

    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        if not line:
            return ""
        return line.rstrip("\r\n")

    if not HAS_TERMIOS:
        try:
            import msvcrt
            chars = []
            while True:
                ch = msvcrt.getwch()
                if ch in ("\r", "\n"):
                    out_file.write("\n")
                    out_file.flush()
                    return "".join(chars)
                if ch == "\x03":
                    raise KeyboardInterrupt
                if ch in ("\x08", "\x7f"):
                    if chars:
                        chars.pop()
                        if mask:
                            out_file.write("\b \b")
                            out_file.flush()
                elif ch in ("\x00", "\xe0"):
                    msvcrt.getwch()
                elif ord(ch) >= 32:
                    chars.append(ch)
                    if mask:
                        out_file.write(mask)
                        out_file.flush()
        except ImportError:
            import getpass
            return getpass.getpass("")

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    chars = []
    try:
        tty.setraw(fd)
        while True:
            ch = sys.stdin.read(1)
            if not ch:
                break
            if ch in ("\r", "\n"):
                break
            if ch == "\x03":
                raise KeyboardInterrupt
            if ch == "\x04":
                break
            if ch in ("\x7f", "\x08"):
                if chars:
                    chars.pop()
                    if mask:
                        out_file.write("\b \b")
                        out_file.flush()
            elif ch == "\x15":
                if chars:
                    if mask:
                        out_file.write("\b \b" * len(chars))
                        out_file.flush()
                    chars.clear()
            elif ch == "\x1b":
                # Drain escape sequences (arrow keys, bracketed paste markers, etc.)
                try:
                    if select.select([fd], [], [], 0.01)[0]:
                        nxt = sys.stdin.read(1)
                        if nxt in ("[", "O"):
                            while select.select([fd], [], [], 0.01)[0]:
                                seq_ch = sys.stdin.read(1)
                                if not seq_ch or 0x40 <= ord(seq_ch) <= 0x7E:
                                    break
                except Exception:
                    pass
            elif ord(ch) >= 32:
                chars.append(ch)
                if mask:
                    out_file.write(mask)
                    out_file.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    try:
        out_file.write("\n")
        out_file.flush()
    except Exception:
        pass
    return "".join(chars)

def prompt_new_password(console_obj=None, get_password_func=None):
    """Prompt user to create and confirm a password with masked input."""
    con = console_obj or console
    gp = get_password_func if get_password_func is not None else (lambda p: get_password(p, console_obj=con))

    while True:
        pwd = gp("\nCreate Password: ")
        if not pwd:
            con.print("[dim]No password set.[/dim]")
            return None
        confirm = gp("Confirm Password: ")
        if pwd == confirm:
            return pwd
        con.print("[bold red]Passwords do not match. Please try again.[/bold red]")

def get_char(prompt):
    console.print(prompt, end="")
    fd = sys.stdin.fileno()
    if not sys.stdin.isatty() or not HAS_TERMIOS:
        ch = sys.stdin.read(1)
        console.print(ch, end="")
        return ch
        
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    
    if ch == '\x03':
        raise KeyboardInterrupt
        
    console.print(ch, end="")
    return ch

def get_choice(prompt, choices=None, max_option=None):
    use_input = False
    if max_option is not None and max_option >= 10:
        use_input = True
    elif choices is not None:
        if isinstance(choices, int):
            if choices >= 10:
                use_input = True
        elif isinstance(choices, dict):
            for k in choices.keys():
                if (isinstance(k, int) and k >= 10) or len(str(k)) > 1:
                    use_input = True
                    break
        elif hasattr(choices, '__len__'):
            if len(choices) >= 10:
                if hasattr(choices, '__iter__') and all(isinstance(c, str) and len(c) == 1 for c in choices):
                    use_input = False
                else:
                    use_input = True

    if use_input:
        return get_input(prompt)
    else:
        return get_char(prompt)

def prompt_fps(get_char_func=None):
    gc = get_char_func or get_char
    import time
    console.print("\n[bold yellow]Select FPS for GIF:[/bold yellow]")
    console.print(" [bold cyan]1.[/bold cyan] Original FPS")
    console.print(" [bold cyan]2.[/bold cyan] 30 FPS")
    console.print(" [bold cyan]3.[/bold cyan] 60 FPS")
    console.print(" [bold white]B[/bold white]. Back")
    fps_choice = gc("\nSelect Option: ")
    if fps_choice.lower() == 'b':
        console.print()
        return "back", None
    elif fps_choice == '1':
        console.print()
        return "success", None
    elif fps_choice == '2':
        console.print()
        return "success", 30
    elif fps_choice == '3':
        console.print()
        return "success", 60
    else:
        console.print(" [dim]Invalid choice[/dim]")
        time.sleep(0.5)
        return "invalid", None


def prompt_bitrate(get_char_func=None):
    gc = get_char_func or get_char
    import time
    console.print("\n[bold yellow]Select Audio Bitrate for MP3:[/bold yellow]")
    console.print(" [bold cyan]1.[/bold cyan] Default")
    console.print(" [bold cyan]2.[/bold cyan] 128k")
    console.print(" [bold cyan]3.[/bold cyan] 192k")
    console.print(" [bold cyan]4.[/bold cyan] 320k")
    console.print(" [bold white]B[/bold white]. Back")
    bitrate_choice = gc("\nSelect Option: ")
    if bitrate_choice.lower() == 'b':
        console.print()
        return "back", None
    elif bitrate_choice == '1':
        console.print()
        return "success", None
    elif bitrate_choice == '2':
        console.print()
        return "success", "128k"
    elif bitrate_choice == '3':
        console.print()
        return "success", "192k"
    elif bitrate_choice == '4':
        console.print()
        return "success", "320k"
    else:
        console.print(" [dim]Invalid choice[/dim]")
        time.sleep(0.5)
        return "invalid", None


def prompt_strip_metadata(get_char_func=None):
    gc = get_char_func or get_char
    import time
    console.print("\n[bold yellow]Strip metadata (EXIF/IPTC) for privacy?[/bold yellow]")
    console.print(" [bold cyan]1.[/bold cyan] Yes")
    console.print(" [bold cyan]2.[/bold cyan] No")
    console.print(" [bold white]B[/bold white]. Back")
    choice = gc("\nSelect Option: ")
    if choice.lower() == 'b':
        console.print()
        return "back", False
    elif choice.lower() in ('1', 'y'):
        console.print()
        return "success", True
    elif choice.lower() in ('2', 'n'):
        console.print()
        return "success", False
    else:
        console.print(" [dim]Invalid choice[/dim]")
        time.sleep(0.5)
        return "invalid", False

def prompt_video_fps(get_char_func=None, get_input_func=None, allow_default=True):
    gc = get_char_func or get_char
    gi = get_input_func or get_input
    import math
    import time

    console.print("\n[bold yellow]Select FPS:[/bold yellow] [dim](videos at or below target stay as is)[/dim]")
    if allow_default:
        console.print(" [bold cyan]1.[/bold cyan] Default FPS")
        console.print(" [bold cyan]2.[/bold cyan] 30 FPS")
        console.print(" [bold cyan]3.[/bold cyan] 60 FPS")
        console.print(" [bold cyan]4.[/bold cyan] Custom FPS")
    else:
        console.print(" [bold cyan]1.[/bold cyan] 30 FPS")
        console.print(" [bold cyan]2.[/bold cyan] 60 FPS")
        console.print(" [bold cyan]3.[/bold cyan] Custom FPS")
        console.print(" [bold cyan]4.[/bold cyan] Skip")
    console.print(" [bold white]B[/bold white]. Back")
    choice = gc("\nSelect Option: ")
    if choice.lower() == 'b':
        console.print()
        return "back", None

    if allow_default:
        option_map = {'1': None, '2': 30, '3': 60}
        custom_choice = '4'
    else:
        option_map = {'1': 30, '2': 60, '4': None}
        custom_choice = '3'

    if choice in option_map:
        console.print()
        return "success", option_map[choice]
    elif choice == custom_choice:
        val_str = gi("\nEnter FPS: ")
        try:
            val = float(val_str)
            if not math.isfinite(val) or val <= 0:
                raise ValueError
            return "success", val
        except ValueError:
            console.print("[bold red]Invalid FPS.[/bold red]")
            time.sleep(0.5)
            return "invalid", None
    else:
        console.print(" [dim]Invalid choice[/dim]")
        time.sleep(0.5)
        return "invalid", None


def prompt_resolution(get_char_func=None, get_input_func=None, console_obj=None):
    con = console_obj or console
    gc = get_char_func or get_char
    gi = get_input_func or get_input
    import time
    from modules.resize import parse_resolution

    con.print("\n[bold yellow]Select Target Resolution:[/bold yellow] [dim](shorter side; files at or below target stay as is)[/dim]")
    con.print(" [bold cyan]1.[/bold cyan] 4K (2160p)")
    con.print(" [bold cyan]2.[/bold cyan] 1440p (2K)")
    con.print(" [bold cyan]3.[/bold cyan] 1080p (Full HD)")
    con.print(" [bold cyan]4.[/bold cyan] 720p (HD)")
    con.print(" [bold cyan]5.[/bold cyan] 480p")
    con.print(" [bold cyan]6.[/bold cyan] 360p")
    con.print(" [bold cyan]7.[/bold cyan] Custom (e.g., 144p, 240p, 540p)")
    con.print(" [bold white]B[/bold white]. Back")
    choice = gc("\nSelect Option: ")
    if choice.lower() == 'b':
        con.print()
        return "back", None

    option_map = {
        '1': 2160,
        '2': 1440,
        '3': 1080,
        '4': 720,
        '5': 480,
        '6': 360,
    }
    if choice in option_map:
        con.print()
        return "success", option_map[choice]
    elif choice == '7':
        val_str = gi("\nEnter target resolution (e.g. 144p, 720p, 4K): ")
        if not val_str or val_str.lower() == 'b':
            return "invalid", None
        try:
            val = parse_resolution(val_str)
            return "success", val
        except ValueError:
            con.print("[bold red]Invalid resolution.[/bold red]")
            time.sleep(0.5)
            return "invalid", None
    else:
        con.print(" [dim]Invalid choice[/dim]")
        time.sleep(0.5)
        return "invalid", None


def clean_paths(path_str):
    if not path_str:
        return []
    if isinstance(path_str, list):
        resolved = []
        for item in path_str:
            resolved.extend(clean_paths(item))
        return resolved
    
    path_str = path_str.replace("\n", "").replace("\r", "").replace("\t", "").strip()
    
    if path_str == "-":
        return ["-"]
    
    # If entire path_str exists as a single file or directory, treat it as one path.
    # This prevents splitting a single path that has spaces but no quotes/escapes.
    try:
        if os.path.exists(os.path.expanduser(path_str)):
            return [path_str]
    except:
        pass
        
    try:
        # Handle shell-escaped paths, quoted paths, and multiple paths separated by spaces
        # shlex.split correctly handles cases like 'History\ \&\ Practice.pdf'
        # or multiple paths like '/path/1' '/path/2' or '/path/1 /path/2'
        if " " in path_str or "\\" in path_str or "'" in path_str or '"' in path_str:
            parts = shlex.split(path_str)
            if parts:
                return [p.strip() for p in parts if p.strip()]
    except:
        pass
    
    # Fallback to manual stripping of quotes if shlex fails or no special chars
    return [path_str.strip("'").strip('"').strip()]


def flush_stdin():
    if termios is not None:
        try:
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        except:
            pass


def prompt_paths(action: str, allow_folders: bool = True, console_obj=None, get_input_func=None, flush_stdin_func=None, clean_paths_func=None):
    con = console_obj or console
    gi = get_input_func or get_input
    fs = flush_stdin_func or flush_stdin
    cp = clean_paths_func or clean_paths
    target_type = "file or folder" if allow_folders else "file"
    con.print(f"\n[bold yellow]Enter {target_type} path(s) to {action}:[/bold yellow]")
    con.print("[dim](Tip: You can either paste or drag and drop here)[/dim]")
    fs()
    paths = cp(gi("Path: "))
    fs()
    return paths


def prompt_destination(console_obj=None, get_input_func=None, flush_stdin_func=None, clean_paths_func=None):
    """Prompt for an optional destination folder path; blank input defaults to the same folder."""
    con = console_obj or console
    gi = get_input_func or get_input
    fs = flush_stdin_func or flush_stdin
    cp = clean_paths_func or clean_paths

    while True:
        con.print("\n[bold yellow]Enter destination folder path:[/bold yellow]")
        con.print("[dim](Leave blank for same folder; you can paste or drag and drop here)[/dim]")
        fs()
        raw = gi("Destination: ")
        fs()
        if not raw or not raw.strip():
            return None

        dest_paths = cp(raw)
        if not dest_paths:
            return None

        dest_path = Path(os.path.expanduser(dest_paths[0]))
        if dest_path.exists() and not dest_path.is_dir():
            con.print(f"[bold red]Error: '{dest_path}' is a file, not a folder. Please enter a folder path.[/bold red]")
            continue
        invalid_ancestor = next((p for p in dest_path.parents if p.exists() and not p.is_dir()), None)
        if invalid_ancestor is not None:
            con.print(f"[bold red]Error: '{invalid_ancestor}' is a file, cannot create destination folder under it.[/bold red]")
            continue
        return str(dest_path)

