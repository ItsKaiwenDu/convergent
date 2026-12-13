import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import convergent
from convergent import Converter, build_parser, prompt_paths
from customs import console as console_mod
from customs import file_process, shortcut
from modules import combine


def _make_sample_png(path: Path, width: int = 32, height: int = 24) -> Path:
    if shutil.which("magick"):
        subprocess.run(
            ["magick", "-size", f"{width}x{height}", "xc:steelblue", str(path)],
            check=True,
            capture_output=True,
        )
        return path
    import zlib

    def chunk(kind, data):
        return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", zlib.crc32(kind + data))

    raw_row = b"\x00" + (b"\x10\x80\xff" * width)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack("!2I5B", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw_row * height))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)
    return path


class TestCLIFlags(unittest.TestCase):
    def setUp(self):
        self.parser = build_parser()
        self.conv = Converter()

    def test_default_flags(self):
        args = self.parser.parse_args([])
        self.assertFalse(args.no_cache)
        self.assertIsNone(args.cache_ttl)
        self.assertFalse(args.overwrite)
        self.assertFalse(args.skip)
        self.assertFalse(args.strip_metadata)
        self.assertEqual(args.hwaccel, "auto")
        self.assertEqual(args.model, "base")
        self.assertEqual(args.md_pdf_mode, "formatted")
        self.assertFalse(args.mcp)
        self.assertFalse(args.resume)
        self.assertFalse(args.stt)
        self.assertIsNone(args.shortcut_key)
        self.assertIsNone(args.dpi)
        self.assertFalse(args.install_deps)

    def test_custom_flags_parsing(self):
        args = self.parser.parse_args([
            "--from", "JPG",
            "--to", "PNG",
            "--path", "/path/to/img.jpg",
            "--jobs", "4",
            "--overwrite",
            "--strip-metadata",
            "--dpi", "300",
            "--no-cache",
            "--cache-ttl", "14.5",
        ])
        self.assertEqual(args.from_fmt, "JPG")
        self.assertEqual(args.to_fmt, "PNG")
        self.assertEqual(args.path, ["/path/to/img.jpg"])
        self.assertEqual(args.jobs, 4)
        self.assertTrue(args.overwrite)
        self.assertTrue(args.strip_metadata)
        self.assertEqual(args.dpi, 300)
        self.assertTrue(args.no_cache)
        self.assertEqual(args.cache_ttl, 14.5)

        self.assertTrue(self.parser.parse_args(["--force"]).no_cache)
        self.assertTrue(self.parser.parse_args(["--mcp"]).mcp)
        self.assertTrue(self.parser.parse_args(["--resume"]).resume)
        self.assertTrue(self.parser.parse_args(["--install-deps"]).install_deps)

    def test_stt_flags_parsing(self):
        args = self.parser.parse_args([
            "--from", "MP4",
            "--to", "TXT",
            "--stt",
            "--model", "turbo",
            "--language", "en",
        ])
        self.assertTrue(args.stt)
        self.assertEqual(args.model, "turbo")
        self.assertEqual(args.language, "en")

    def test_invalid_choices(self):
        with self.assertRaises(SystemExit):
            with patch("sys.stderr"):
                self.parser.parse_args(["--hwaccel", "invalid_accel"])

        with self.assertRaises(SystemExit):
            with patch("sys.stderr"):
                self.parser.parse_args(["--model", "invalid_model"])

        with self.assertRaises(SystemExit):
            with patch("sys.stderr"):
                self.parser.parse_args(["--md-pdf-mode", "invalid_mode"])

    def test_converter_categories_and_formats(self):
        self.assertIn("2", self.conv.categories)
        self.assertIn("3", self.conv.categories)
        self.assertIn("4", self.conv.categories)
        self.assertIn("5", self.conv.categories)

        self.assertEqual(self.conv.categories["2"]["name"], "Image")
        self.assertEqual(self.conv.categories["3"]["name"], "Video")
        self.assertEqual(self.conv.categories["4"]["name"], "Audio")
        self.assertEqual(self.conv.categories["5"]["name"], "Document")

        self.assertIn("JPG", self.conv.formats)
        self.assertIn("MP4", self.conv.formats)
        self.assertIn("MP3", self.conv.formats)
        self.assertIn("PDF", self.conv.formats)
        self.assertIn("HTML", self.conv.formats)
        self.assertIn("HTML", self.conv.categories["5"]["extensions"])
        self.assertIn("TXT", self.conv.formats)
        self.assertIn("TXT", self.conv.categories["5"]["extensions"])

    def test_resume_reuses_saved_settings(self):
        from convergent import main
        from customs.file_process import retry_options

        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "recording.wav"
            src.touch()
            saved = dict(
                paths=[str(src)],
                source_formats=["WAV"],
                target_format="TXT",
                stt=True,
                model="turbo",
                language="zh",
                hwaccel="none",
                dpi=150,
            )
            with patch("sys.argv", ["convergent.py", "--resume"]), \
                 patch("convergent.load_failed_run", return_value=saved), \
                 patch("convergent.Converter.process", return_value=[src.with_suffix(".txt")]) as process:
                with self.assertRaises(SystemExit) as result:
                    main()
            self.assertEqual(result.exception.code, 0)
            for key, value in retry_options(saved).items():
                self.assertEqual(process.call_args.kwargs[key], value)

    def test_interactive_mode_exits_cleanly_without_tty(self):
        from convergent import main

        with patch("sys.argv", ["convergent.py"]), \
             patch("sys.stdin.isatty", return_value=False), \
             patch("convergent.clear_screen"), \
             patch("convergent.flush_stdin"), \
             patch("convergent.get_input", return_value=""):
            with self.assertRaises(SystemExit) as result:
                main()
        self.assertEqual(result.exception.code, 1)

    def test_cli_skip_existing_outputs_exits_zero_without_failures(self):
        from convergent import main

        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "sample.png"
            src.write_bytes(b"png")

            def fake_process(*args, **kwargs):
                kwargs["skipped_out_list"].append(str(src.with_suffix(".jpg")))
                return []

            with patch("sys.argv", ["convergent.py", "--from", "PNG", "--to", "JPG", "--path", str(src), "--skip"]), \
                 patch("convergent.Converter.process", side_effect=fake_process):
                with self.assertRaises(SystemExit) as result:
                    main()
            self.assertEqual(result.exception.code, 0)


class TestCLIFlow(unittest.TestCase):
    def setUp(self):
        for target in ("convergent.ensure_dependencies", "modules.resize.ensure_dependencies"):
            dependency_patch = patch(target, return_value=True)
            dependency_patch.start()
            self.addCleanup(dependency_patch.stop)
        self.conv = Converter()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_inspect_paths_single_file(self):
        f = self.test_dir / "video.mp4"
        f.touch()
        has_file, has_dir, exts = shortcut.inspect_paths([str(f)])
        self.assertTrue(has_file)
        self.assertFalse(has_dir)
        self.assertEqual(exts, {"mp4"})

    def test_inspect_paths_compound_archive(self):
        f = self.test_dir / "archive.tar.gz"
        f.touch()
        has_file, has_dir, exts = shortcut.inspect_paths([str(f)])
        self.assertTrue(has_file)
        self.assertFalse(has_dir)
        self.assertIn("tar.gz", exts)

    def test_inspect_paths_directory(self):
        f1 = self.test_dir / "image.jpg"
        f2 = self.test_dir / "doc.pdf"
        f1.touch()
        f2.touch()
        has_file, has_dir, exts = shortcut.inspect_paths([str(self.test_dir)])
        self.assertFalse(has_file)
        self.assertTrue(has_dir)
        self.assertEqual(exts, {"jpg", "pdf"})

    def test_applicable_entries_by_file_type(self):
        cases = [
            (
                "test.mp4",
                {"combine", "split", "resize", "convert", "compress", "stt"},
                {"decompress", "ocr"},
            ),
            (
                "test.mov",
                {"resize", "convert", "compress", "stt"},
                {"decompress", "ocr"},
            ),
            (
                "photo.heic",
                {"resize", "convert", "compress", "ocr"},
                {"combine", "split", "decompress", "stt"},
            ),
            (
                "photo.webp",
                {"convert", "compress", "ocr"},
                {"combine", "split", "decompress", "stt", "resize"},
            ),
            (
                "document.pdf",
                {"resize", "combine", "split", "convert", "ocr", "compress"},
                set(),
            ),
        ]
        for filename, expected_in, expected_out in cases:
            with self.subTest(filename=filename):
                f = self.test_dir / filename
                f.touch()
                entries = shortcut.get_applicable_menu_entries(self.conv, [str(f)])
                operations = [e["operation"] for e in entries]
                for op in expected_in:
                    self.assertIn(op, operations)
                for op in expected_out:
                    self.assertNotIn(op, operations)
                expected_keys = [str(i) for i in range(len(entries))]
                actual_keys = [e["key"] for e in entries]
                self.assertEqual(actual_keys, expected_keys)

    def test_applicable_entries_for_folder_excludes_split_and_decompress(self):
        f = self.test_dir / "video.mp4"
        f.touch()
        entries = shortcut.get_applicable_menu_entries(self.conv, [str(self.test_dir)])
        operations = [e["operation"] for e in entries]

        self.assertNotIn("split", operations)
        self.assertNotIn("decompress", operations)
        self.assertIn("combine", operations)
        self.assertIn("resize", operations)
        self.assertIn("convert", operations)
        self.assertIn("compress", operations)
        self.assertIn("stt", operations)

        expected_keys = [str(i) for i in range(len(entries))]
        actual_keys = [e["key"] for e in entries]
        self.assertEqual(actual_keys, expected_keys)

    def test_applicable_entries_for_archive_file(self):
        f = self.test_dir / "archive.zip"
        f.touch()
        entries = shortcut.get_applicable_menu_entries(self.conv, [str(f)])
        operations = [e["operation"] for e in entries]

        self.assertIn("compress", operations)
        self.assertIn("decompress", operations)
        self.assertNotIn("split", operations)
        self.assertNotIn("combine", operations)
        self.assertNotIn("resize", operations)

        expected_keys = [str(i) for i in range(len(entries))]
        actual_keys = [e["key"] for e in entries]
        self.assertEqual(actual_keys, expected_keys)

    def test_applicable_entries_unknown_format(self):
        f = self.test_dir / "data.xyz"
        f.touch()
        entries = shortcut.get_applicable_menu_entries(self.conv, [str(f)])
        self.assertEqual(entries, [])

    def test_unsupported_format_guardrail(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        f = self.test_dir / "unknown.xyz"
        f.touch()
        input_responses = [str(f), "q"]

        with patch("convergent.console", test_console), \
             patch("convergent.clear_screen"), \
             patch("convergent.flush_stdin"), \
             patch("convergent.get_input", side_effect=input_responses), \
             patch("convergent.get_char"), \
             patch("customs.shortcut.load_shortcuts", return_value={}), \
             patch("convergent.load_failed_run", return_value=None), \
             patch("sys.argv", ["convergent.py"]):
            convergent.main()

        output = out_io.getvalue()
        self.assertIn("Oops sorry! This file format (.xyz) is not supported.", output)
        self.assertIn("Try another file (or Q to Quit):", output)
        self.assertIn("Exiting...", output)

    def test_empty_folder_guardrail(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        empty_d = self.test_dir / "empty_dir"
        empty_d.mkdir()
        input_responses = [str(empty_d), "q"]

        with patch("convergent.console", test_console), \
             patch("convergent.clear_screen"), \
             patch("convergent.flush_stdin"), \
             patch("convergent.get_input", side_effect=input_responses), \
             patch("convergent.get_char"), \
             patch("customs.shortcut.load_shortcuts", return_value={}), \
             patch("convergent.load_failed_run", return_value=None), \
             patch("sys.argv", ["convergent.py"]):
            convergent.main()

        output = out_io.getvalue()
        self.assertIn("Oops sorry! This folder is empty.", output)
        self.assertIn("Try another file (or Q to Quit):", output)
        self.assertIn("Exiting...", output)

    def test_folder_with_no_supported_formats_guardrail(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        folder = self.test_dir / "folder_xyz"
        folder.mkdir()
        (folder / "file.xyz").touch()
        input_responses = [str(folder), "q"]

        with patch("convergent.console", test_console), \
             patch("convergent.clear_screen"), \
             patch("convergent.flush_stdin"), \
             patch("convergent.get_input", side_effect=input_responses), \
             patch("convergent.get_char"), \
             patch("customs.shortcut.load_shortcuts", return_value={}), \
             patch("convergent.load_failed_run", return_value=None), \
             patch("sys.argv", ["convergent.py"]):
            convergent.main()

        output = out_io.getvalue()
        self.assertIn("Oops sorry! No supported files found in this folder (.xyz).", output)
        self.assertIn("Try another file (or Q to Quit):", output)
        self.assertIn("Exiting...", output)

    def test_guardrail_retry_with_valid_file(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        bad_file = self.test_dir / "bad.xyz"
        bad_file.touch()
        good_file = self.test_dir / "good.mp4"
        good_file.touch()

        input_responses = [str(bad_file), str(good_file), "q"]
        char_responses = ["b"]

        with patch("convergent.console", test_console), \
             patch("convergent.clear_screen"), \
             patch("convergent.flush_stdin"), \
             patch("convergent.get_input", side_effect=input_responses), \
             patch("convergent.get_char", side_effect=char_responses), \
             patch("customs.shortcut.load_shortcuts", return_value={}), \
             patch("convergent.load_failed_run", return_value=None), \
             patch("sys.argv", ["convergent.py"]):
            convergent.main()

        output = out_io.getvalue()
        self.assertIn("Oops sorry! This file format (.xyz) is not supported.", output)
        self.assertIn("Detected: good.mp4", output)

    def test_interactive_main_flow(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        f = self.test_dir / "sample.mp4"
        f.touch()
        input_responses = [str(f), "q"]
        char_responses = ["b"]

        with patch("convergent.console", test_console), \
             patch("convergent.clear_screen"), \
             patch("convergent.flush_stdin"), \
             patch("convergent.get_input", side_effect=input_responses), \
             patch("convergent.get_char", side_effect=char_responses), \
             patch("customs.shortcut.load_shortcuts", return_value={}), \
             patch("convergent.load_failed_run", return_value=None), \
             patch("sys.argv", ["convergent.py"]):
            convergent.main()

        output = out_io.getvalue()
        self.assertIn("Convergent", output)
        self.assertIn("Enter shortcut or file/folder path(s) to continue:", output)
        self.assertIn("Detected: sample.mp4", output)
        self.assertIn("Operations:", output)
        self.assertNotIn("Convert from:", output)
        self.assertIn("(Other choices are hidden based on detected file format)", output)
        self.assertIn("0. Combine", output)
        self.assertIn("1. Split", output)
        self.assertIn("2. Resize", output)
        self.assertIn("3. Convert", output)
        self.assertNotIn("3. Video", output)
        self.assertIn("4. Compress", output)
        self.assertIn("5. STT", output)
        self.assertNotIn("Decompress", output)
        self.assertNotIn("OCR", output)
        self.assertNotIn("docx, gif, mp3, mp4, pdf, pptx, txt", output)

    def test_interactive_png_operations_menu(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        f = self.test_dir / "Banner.png"
        f.touch()
        input_responses = [str(f), "q"]
        char_responses = ["b"]

        with patch("convergent.console", test_console), \
             patch("convergent.clear_screen"), \
             patch("convergent.flush_stdin"), \
             patch("convergent.get_input", side_effect=input_responses), \
             patch("convergent.get_char", side_effect=char_responses), \
             patch("customs.shortcut.load_shortcuts", return_value={}), \
             patch("convergent.load_failed_run", return_value=None), \
             patch("sys.argv", ["convergent.py"]):
            convergent.main()

        output = out_io.getvalue()
        self.assertIn("Detected: Banner.png", output)
        self.assertIn("Operations:", output)
        self.assertIn("0. Resize", output)
        self.assertIn("1. Convert", output)
        self.assertNotIn("1. Image", output)
        self.assertIn("2. Compress", output)
        self.assertIn("3. OCR", output)

    def test_handle_convert_target_keys_and_selection(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        img_file = self.test_dir / "test.png"
        img_file.touch()

        with patch.object(self.conv, "process", return_value=["test.txt"]) as mock_proc, \
             patch("convergent.prompt_move_files"):
            status = convergent.handle_convert(
                self.conv, "2", [str(img_file)], test_console,
                get_char=lambda prompt: "!",
                get_choice=lambda prompt, choices=None: "!",
                get_input=lambda prompt: "",
                prompt_fps=lambda: ("success", None),
                prompt_bitrate=lambda: ("success", None),
                prompt_strip_metadata=lambda: ("success", False),
                check_and_prompt_md_pdf=lambda *args, **kwargs: None,
                time=MagicMock(),
            )
            self.assertTrue(status)
            mock_proc.assert_called_once()
            self.assertEqual(mock_proc.call_args[0][1], "TXT")

        output = out_io.getvalue()
        self.assertIn("Convert to:", output)
        self.assertIn("0. avif", output)
        self.assertIn("9. tif", output)
        self.assertIn("!. txt", output)
        self.assertIn("@. webp", output)

    def test_same_format_strip_metadata(self):
        img_file = self.test_dir / "sample.jpg"
        img_file.write_bytes(b"dummy image content")

        name, success, msg, dur = file_process.process_single_file(self.conv, img_file, "JPG", strip_metadata=False)
        self.assertTrue(success)
        self.assertEqual(msg, "Skipped (Same format)")
        self.assertTrue(img_file.exists())

        with patch.object(self.conv, "convert_image", return_value=(True, "")) as mock_convert:
            name, success, msg, dur = file_process.process_single_file(self.conv, img_file, "JPG", strip_metadata=True)
            self.assertTrue(success)
            self.assertEqual(msg, "")
            self.assertTrue(img_file.exists())
            mock_convert.assert_called_once_with(
                img_file, "JPG", fps=None, bitrate=None, md_pdf_mode=None, strip_metadata=True,
                ocr=False, stt=False, model="base", language=None, hwaccel="auto", dpi=None,
            )

    def test_print_source_menu_no_auto_highlight(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=True, color_system="truecolor", no_color=False)
        shortcut.print_source_menu(test_console, self.conv, "Select source category:")
        output = out_io.getvalue()

        self.assertIn("\x1b[1;36m7.", output)
        self.assertNotIn("\x1b[1;35mtar.", output)
        self.assertNotIn("\x1b[1m(", output)
        self.assertIn("tar.(gz/bz2/xz)", output)
        self.assertIn("docx, html, md, pdf, pptx, rtf, txt", output)
        self.assertIn("mp4, mov, jpg, png, heic, pdf", output)

    def test_stt_back_navigation(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)
        audio_file = self.test_dir / "speech.mp3"
        audio_file.touch()

        char_inputs = ["1", "b", "2", "1"]

        with patch.object(self.conv, "process", return_value=["speech.srt"]) as mock_process, \
             patch("convergent.prompt_move_files"):
            res = convergent.handle_stt(
                self.conv, [str(audio_file)], test_console,
                get_char=lambda p: char_inputs.pop(0),
                get_input=lambda p: "",
                time=MagicMock(),
            )
            self.assertTrue(res)
            self.assertEqual(mock_process.call_args[0][1], "SRT")

    def test_convert_multi_step_back_navigation(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)
        vid_file = self.test_dir / "clip.mp4"
        vid_file.touch()

        chosen_targets = ["GIF", "MP3"]

        def mock_get_choice(prompt, choices):
            target = chosen_targets.pop(0)
            return next(k for k, v in choices.items() if v == target)

        mock_fps = MagicMock(return_value=("back", None))
        mock_bitrate = MagicMock(return_value=("success", "192k"))

        with patch.object(self.conv, "process", return_value=["clip.mp3"]) as mock_process, \
             patch("convergent.prompt_move_files"):
            res = convergent.handle_convert(
                self.conv, "3", [str(vid_file)], test_console,
                get_char=lambda p: "",
                get_choice=mock_get_choice,
                get_input=lambda p: "",
                prompt_fps=mock_fps,
                prompt_bitrate=mock_bitrate,
                prompt_strip_metadata=convergent.prompt_strip_metadata,
                check_and_prompt_md_pdf=convergent.check_and_prompt_md_pdf,
                time=MagicMock(),
            )
            self.assertTrue(res)
            mock_fps.assert_called_once()
            mock_bitrate.assert_called_once()
            self.assertEqual(mock_process.call_args[0][1], "MP3")
            self.assertEqual(mock_process.call_args[1]["bitrate"], "192k")

    def test_prompt_destination_and_post_options_no_move(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        res_blank = console_mod.prompt_destination(
            console_obj=test_console,
            get_input_func=lambda p="": "",
            flush_stdin_func=lambda: None,
        )
        self.assertIsNone(res_blank)
        output_text = out_io.getvalue()
        self.assertIn("Enter destination folder path:", output_text)
        self.assertIn("Leave blank for same folder", output_text)

        existing_file = self.test_dir / "not_a_dir.txt"
        existing_file.write_text("hi")
        valid_dest = self.test_dir / "valid_dest"
        prompts = [str(existing_file), str(valid_dest)]
        res_valid = console_mod.prompt_destination(
            console_obj=test_console,
            get_input_func=lambda p="": prompts.pop(0),
            flush_stdin_func=lambda: None,
        )
        self.assertEqual(Path(res_valid), valid_dest)
        self.assertIn("is a file, not a folder", " ".join(out_io.getvalue().split()))

        post_io = StringIO()
        post_console = Console(file=post_io, force_terminal=False)
        out_file = self.test_dir / "converted.jpg"
        out_file.touch()
        orig_file = self.test_dir / "orig.png"
        orig_file.touch()
        file_process.prompt_move_files(
            post_console,
            get_char=lambda p="": "\n",
            get_input=lambda p="": "",
            file_paths=[out_file],
            original_files=[orig_file],
        )
        post_text = post_io.getvalue()
        self.assertIn("Delete original files", post_text)
        self.assertIn("Undo", post_text)
        self.assertIn("Quit", post_text)
        self.assertNotIn("Move converted files", post_text)

    @unittest.skipUnless(
        bool((sys.platform == "darwin" and shutil.which("sips")) or shutil.which("magick") or shutil.which("convert")),
        "ImageMagick or sips required",
    )
    def test_destination_before_operation_for_all_options(self):
        # 1. Convert -> custom destination
        png_file = _make_sample_png(self.test_dir / "sample.png")
        convert_dest = self.test_dir / "convert_dest"
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        with patch("convergent.ensure_dependencies", return_value=True), \
             patch("convergent.prompt_move_files") as mock_post, \
             patch("convergent.flush_stdin"):
            ok = convergent.handle_convert(
                self.conv, "2", [str(png_file)], test_console,
                get_char=lambda p="": "6",
                get_choice=lambda p="", choices=None: next(k for k, v in choices.items() if v == "JPG"),
                get_input=lambda p="": str(convert_dest),
                prompt_fps=lambda: ("success", None),
                prompt_bitrate=lambda: ("success", None),
                prompt_strip_metadata=lambda: ("success", False),
                check_and_prompt_md_pdf=lambda *a, **k: None,
                time=MagicMock(),
            )
        self.assertTrue(ok)
        self.assertTrue((convert_dest / "sample.jpg").exists())
        mock_post.assert_called_once()

        # 2. Combine TXT -> custom destination
        t1 = self.test_dir / "a.txt"
        t2 = self.test_dir / "b.txt"
        t1.write_text("one\n")
        t2.write_text("two\n")
        combine_dest = self.test_dir / "combine_dest"
        combine_inputs = ["c", "merged.txt", str(combine_dest)]
        with patch("modules.combine.console", test_console), \
             patch("modules.combine.get_input", side_effect=lambda p="": combine_inputs.pop(0)), \
             patch("modules.combine.flush_stdin"):
            merged = combine.combine_txt([str(t1), str(t2)], interactive=True)
        self.assertEqual(Path(merged).resolve(), (combine_dest / "merged.txt").resolve())
        self.assertTrue((combine_dest / "merged.txt").exists())

        # 3. Compress + Decompress -> custom destination
        compress_dest = self.test_dir / "compress_dest"
        comp_chars = ["6", "n"]
        comp_inputs = ["my_archive", str(compress_dest)]
        with patch("convergent.ensure_dependencies", return_value=True), \
             patch("convergent.prompt_move_files"), \
             patch("convergent.flush_stdin"):
            comp_ok = convergent.handle_compress(
                self.conv, [str(t1)], test_console,
                get_char=lambda p="": comp_chars.pop(0),
                get_input=lambda p="": comp_inputs.pop(0),
                time=MagicMock(),
            )
        self.assertTrue(comp_ok)
        archive_path = compress_dest / "my_archive.zip"
        self.assertTrue(archive_path.exists())

        decomp_dest = self.test_dir / "decomp_dest"
        with patch("convergent.ensure_dependencies", return_value=True), \
             patch("convergent.prompt_move_files"):
            decomp_ok = convergent.handle_decompress(
                self.conv, [str(archive_path)], test_console,
                get_char=lambda p="": "\n",
                get_input=lambda p="": str(decomp_dest),
                flush_stdin=lambda: None,
                clean_paths=console_mod.clean_paths,
            )
        self.assertTrue(decomp_ok)
        self.assertTrue((decomp_dest / "a.txt").exists())

        # 4. OCR + STT -> custom destination forwarded to conv.process
        ocr_dest = self.test_dir / "ocr_dest"
        with patch.object(self.conv, "process", return_value=[ocr_dest / "sample.txt"]) as mock_ocr, \
             patch("convergent.prompt_move_files"), \
             patch("convergent.flush_stdin"):
            ocr_ok = convergent.handle_ocr(
                self.conv, [str(png_file)], test_console,
                get_char=lambda p="": "1",
                get_input=lambda p="": str(ocr_dest),
                time=MagicMock(),
            )
        self.assertTrue(ocr_ok)
        self.assertEqual(mock_ocr.call_args[1]["output_dir"], str(ocr_dest))

        stt_dest = self.test_dir / "stt_dest"
        stt_chars = ["1", "1"]
        with patch.object(self.conv, "process", return_value=[stt_dest / "clip.txt"]) as mock_stt, \
             patch("convergent.prompt_move_files"), \
             patch("convergent.flush_stdin"):
            stt_ok = convergent.handle_stt(
                self.conv, [str(self.test_dir / "clip.mp3")], test_console,
                get_char=lambda p="": stt_chars.pop(0),
                get_input=lambda p="": str(stt_dest),
                time=MagicMock(),
            )
        self.assertTrue(stt_ok)
        self.assertEqual(mock_stt.call_args[1]["output_dir"], str(stt_dest))


class TestShortcutsAndPrompts(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_prompt_paths_file_or_folder(self):
        output_io = StringIO()
        test_console = Console(file=output_io, force_terminal=False)

        with patch("convergent.console", test_console), \
             patch("convergent.get_input", return_value="/path/to/test"), \
             patch("convergent.flush_stdin"):
            paths = prompt_paths("convert", allow_folders=True)

        self.assertEqual(paths, ["/path/to/test"])
        output = output_io.getvalue()
        self.assertIn("Enter file or folder path(s) to convert:", output)
        self.assertIn("(Tip: You can either paste or drag and drop here)", output)

    def test_prompt_paths_file_only(self):
        output_io = StringIO()
        test_console = Console(file=output_io, force_terminal=False)

        with patch("convergent.console", test_console), \
             patch("convergent.get_input", return_value="/path/to/doc.pdf"), \
             patch("convergent.flush_stdin"):
            paths = prompt_paths("split", allow_folders=False)

        self.assertEqual(paths, ["/path/to/doc.pdf"])
        output = output_io.getvalue()
        self.assertIn("Enter file path(s) to split:", output)
        self.assertNotIn("folder", output)
        self.assertIn("(Tip: You can either paste or drag and drop here)", output)

    def test_all_action_formats(self):
        actions = [
            ("combine", True, "Enter file or folder path(s) to combine:"),
            ("split", False, "Enter file path(s) to split:"),
            ("resize", True, "Enter file or folder path(s) to resize:"),
            ("compress", True, "Enter file or folder path(s) to compress:"),
            ("decompress", False, "Enter file path(s) to decompress:"),
            ("OCR", True, "Enter file or folder path(s) to OCR:"),
            ("transcribe (STT)", True, "Enter file or folder path(s) to transcribe (STT):"),
            ("convert", True, "Enter file or folder path(s) to convert:"),
        ]

        for action, allow_folders, expected_header in actions:
            output_io = StringIO()
            test_console = Console(file=output_io, force_terminal=False)
            with patch("convergent.console", test_console), \
                 patch("convergent.get_input", return_value="foo.txt"), \
                 patch("convergent.flush_stdin"):
                prompt_paths(action, allow_folders=allow_folders)
            output = output_io.getvalue()
            self.assertIn(expected_header, output)

    def test_shortcut_resolve_paths_prompts(self):
        test_cases = [
            ({"operation": "split"}, "Enter file path(s) to split:"),
            ({"operation": "decompress"}, "Enter file path(s) to decompress:"),
            ({"operation": "combine"}, "Enter file or folder path(s) to combine:"),
            ({"operation": "convert"}, "Enter file or folder path(s) to convert:"),
            ({"operation": "ocr"}, "Enter file or folder path(s) to OCR:"),
            ({"operation": "stt"}, "Enter file or folder path(s) to transcribe (STT):"),
        ]

        for sc, expected_header in test_cases:
            output_io = StringIO()
            test_console = Console(file=output_io, force_terminal=False)
            paths = shortcut._resolve_shortcut_paths(
                sc,
                paths=None,
                interactive=True,
                console=test_console,
                get_input=lambda p: "sample.txt",
                flush_stdin=lambda: None,
                clean_paths=lambda x: [x] if x else [],
            )
            self.assertEqual(paths, ["sample.txt"])
            output = output_io.getvalue()
            self.assertIn(expected_header, output)
            self.assertIn("(Tip: You can either paste or drag and drop here)", output)

    def test_prompt_paths_add_action(self):
        output_io = StringIO()
        test_console = Console(file=output_io, force_terminal=False)

        with patch("convergent.console", test_console), \
             patch("convergent.get_input", return_value="/path/to/folder"), \
             patch("convergent.flush_stdin"):
            paths = prompt_paths("add", allow_folders=True)

        self.assertEqual(paths, ["/path/to/folder"])
        output = output_io.getvalue()
        self.assertIn("Enter file or folder path(s) to add:", output)
        self.assertIn("(Tip: You can either paste or drag and drop here)", output)

    def test_stt_shortcut_includes_avi(self):
        avi_file = self.dir_path / "clip.avi"
        avi_file.write_bytes(b"RIFF")

        fake_sc = {
            "title": "STT Test",
            "operation": "stt",
            "target_fmt": "TXT",
            "model": "base",
        }
        mock_conv = MagicMock()
        mock_conv.process.return_value = [self.dir_path / "clip.txt"]

        with patch("customs.shortcut.load_shortcuts", return_value={"T": fake_sc}):
            ok = shortcut.run_shortcut(
                mock_conv,
                MagicMock(),
                lambda *a, **k: "",
                lambda *a, **k: "",
                lambda *a, **k: None,
                lambda p: [p],
                lambda *a, **k: None,
                lambda *a, **k: None,
                "T",
                paths=[str(avi_file)],
                interactive=False,
            )

        self.assertTrue(ok)
        self.assertTrue(mock_conv.process.called)
        source_fmts = mock_conv.process.call_args[0][0]
        self.assertIn("AVI", source_fmts)

    def test_handle_combine_and_shortcut_pass_filtered_paths(self):
        pdf1 = self.dir_path / "a.pdf"
        pdf2 = self.dir_path / "b.pdf"
        vid1 = self.dir_path / "c.mp4"
        for f in (pdf1, pdf2, vid1):
            f.write_bytes(b"data")

        out_pdf = self.dir_path / "combined.pdf"
        mock_conv = MagicMock()
        mock_conv.combine_pdfs.return_value = out_pdf

        with patch("convergent.prompt_move_files") as mock_move:
            ok = convergent.handle_combine(
                mock_conv,
                [str(self.dir_path)],
                MagicMock(),
                lambda *a, **k: "",
                lambda *a, **k: "1",
                lambda *a, **k: "",
            )

        self.assertTrue(ok)
        passed_paths = mock_conv.combine_pdfs.call_args[0][0]
        self.assertEqual(sorted(passed_paths), sorted([str(pdf1), str(pdf2)]))
        self.assertEqual(sorted(mock_move.call_args[1]["original_files"]), sorted([str(pdf1), str(pdf2)]))

        mock_conv.reset_mock()
        mock_move_sc = MagicMock()
        ok_sc = shortcut._run_combine_shortcut(
            mock_conv,
            {"combine_type": "pdf"},
            [str(self.dir_path)],
            MagicMock(),
            lambda *a, **k: "",
            lambda *a, **k: "",
            mock_move_sc,
            interactive=True,
        )
        self.assertTrue(ok_sc)
        self.assertEqual(sorted(mock_conv.combine_pdfs.call_args[0][0]), sorted([str(pdf1), str(pdf2)]))
        self.assertEqual(sorted(mock_move_sc.call_args[1]["original_files"]), sorted([str(pdf1), str(pdf2)]))

    def test_tar_zst_and_tzst_recognized_in_shortcut_discovery(self):
        conv = Converter()
        for name in ("bundle.tar.zst", "bundle.tzst"):
            arch = self.dir_path / name
            arch.write_bytes(b"zstd")
            has_file, has_dir, exts = shortcut.inspect_paths([str(arch)])
            self.assertTrue(has_file)
            self.assertFalse(has_dir)
            self.assertTrue(exts & shortcut.ALL_SUPPORTED_EXTENSIONS)
            entries = shortcut.get_applicable_menu_entries(conv, [str(arch)])
            ops = [e["operation"] for e in entries]
            self.assertIn("decompress", ops)

    def test_add_combine_pdf_shortcut_no_get_char_crash(self):
        conv = Converter()
        shortcuts = {}
        chars = iter(["0", "2", "n", ""])
        inputs = iter(["C", "Combine PDFs"])

        with patch("customs.shortcut.save_shortcuts"):
            shortcut.add_shortcut(
                shortcuts,
                conv,
                MagicMock(),
                lambda prompt="": next(chars),
                lambda prompt="": next(inputs),
                lambda: None,
                lambda p: [p],
            )

        self.assertIn("C", shortcuts)
        self.assertEqual(shortcuts["C"]["operation"], "combine")
        self.assertEqual(shortcuts["C"]["combine_type"], "pdf")


if __name__ == "__main__":
    unittest.main()
