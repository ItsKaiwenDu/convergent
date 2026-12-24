import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from convergent import Converter, clean_paths
from customs import file_process, shortcut
from customs.file_process import (
    FORMAT_REGISTRY,
    clear_failed_run,
    get_expected_output_path,
    load_failed_run,
    process,
    process_single_file,
    save_failed_run,
)
from customs.run_command import (
    CURRENT_REQUEST_ID,
    _REQUEST_PROCESSES,
    run_command,
    run_command_output,
    set_request_context,
    terminate_active_processes,
)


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


class TestFileProcess(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)
        self.console = Console(file=StringIO(), force_terminal=False)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_clean_paths_empty(self):
        self.assertEqual(clean_paths(""), [])
        self.assertEqual(clean_paths(None), [])
        self.assertEqual(clean_paths([]), [])

    def test_clean_paths_stdin(self):
        self.assertEqual(clean_paths("-"), ["-"])

    def test_clean_paths_quoted_and_spaces(self):
        test_file = self.dir_path / "My Photo 2026.jpg"
        test_file.write_bytes(b"data")
        self.assertEqual(clean_paths(str(test_file)), [str(test_file)])

        raw = f"'{self.dir_path}/a.jpg' '{self.dir_path}/b.jpg'"
        cleaned = clean_paths(raw)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0], f"{self.dir_path}/a.jpg")
        self.assertEqual(cleaned[1], f"{self.dir_path}/b.jpg")

    def test_format_registry_integrity(self):
        conv = Converter()
        self.assertGreater(len(FORMAT_REGISTRY), 20)

        for fd in FORMAT_REGISTRY:
            self.assertEqual(fd.name, fd.name.upper(), f"Format name {fd.name} should be uppercase")
            self.assertIn(fd.category_id, ["2", "3", "4", "5"], f"Invalid category ID for {fd.name}")
            self.assertGreater(len(fd.targets), 0, f"Targets should not be empty for {fd.name}")
            self.assertNotEqual(fd.name, "JPEG", "JPEG should not exist as a registered format")
            self.assertNotIn("JPEG", fd.targets, f"JPEG should not be in targets for {fd.name}")
            self.assertNotEqual(fd.name, "TIFF", "TIFF should not exist as a registered format")
            self.assertNotIn("TIFF", fd.targets, f"TIFF should not be in targets for {fd.name}")
            self.assertTrue(
                hasattr(conv, fd.handler_method),
                f"Converter is missing handler method '{fd.handler_method}' for {fd.name}",
            )
        self.assertNotIn("JPEG", conv.formats)
        self.assertNotIn("TIFF", conv.formats)
        self.assertIn("TIF", conv.formats)
        self.assertIn("HTML", conv.formats)
        self.assertEqual(conv.formats["HTML"], ["PDF", "MD", "TXT", "DOCX", "RTF"])
        self.assertIn("HTML", conv.formats["DOCX"])
        self.assertIn("HTML", conv.formats["PPTX"])
        self.assertIn("HTML", conv.formats["RTF"])
        self.assertIn("HTML", conv.formats["MD"])
        self.assertIn("TXT", conv.formats)
        self.assertEqual(conv.formats["TXT"], ["PDF", "HTML", "DOCX", "MD", "RTF"])

    def test_ogg_audio_extraction_supported_in_registry(self):
        video_fmts = ["MP4", "MKV", "MOV", "AVI", "WEBM"]
        for vf in video_fmts:
            fdef = next(fd for fd in FORMAT_REGISTRY if fd.name == vf)
            self.assertIn("OGG", fdef.targets)

    def test_expected_output_path_resolution(self):
        pdf_file = self.dir_path / "report.pdf"
        img_file = self.dir_path / "photo.jpg"

        self.assertEqual(
            get_expected_output_path(pdf_file, "JPG"),
            self.dir_path / "report_images",
        )
        self.assertEqual(
            get_expected_output_path(pdf_file, "PNG"),
            self.dir_path / "report_images",
        )
        self.assertEqual(
            get_expected_output_path(pdf_file, "TIF"),
            self.dir_path / "report_images",
        )

        self.assertEqual(
            get_expected_output_path(pdf_file, "TXT"),
            self.dir_path / "report.txt",
        )
        self.assertEqual(
            get_expected_output_path(pdf_file, "MD"),
            self.dir_path / "report.md",
        )
        self.assertEqual(
            get_expected_output_path(pdf_file, "DOCX"),
            self.dir_path / "report.docx",
        )

        self.assertEqual(
            get_expected_output_path(img_file, "PNG"),
            self.dir_path / "photo.png",
        )

    def test_failed_run_lifecycle(self):
        test_failed_file = self.dir_path / ".convergent_failed.json"
        with patch("customs.file_process.FAILED_RUN_FILE", test_failed_file):
            self.assertIsNone(load_failed_run())

            failed_p1 = self.dir_path / "f1.jpg"
            failed_p2 = self.dir_path / "f2.jpg"
            failed_p1.touch()
            failed_p2.touch()

            save_failed_run(
                failed_files=[failed_p1, failed_p2],
                source_formats=["JPG"],
                target_format="PNG",
                fps=30,
                bitrate="192k",
                strip_metadata=True,
                use_cache=True,
            )

            loaded = load_failed_run()
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded["paths"]), 2)
            self.assertEqual(loaded["target_format"], "PNG")
            self.assertEqual(loaded["fps"], 30)
            self.assertEqual(loaded["bitrate"], "192k")
            self.assertTrue(loaded["strip_metadata"])
            self.assertTrue(loaded["use_cache"])

            clear_failed_run()
            self.assertIsNone(load_failed_run())
            self.assertFalse(test_failed_file.exists())

    def test_process_single_file_unsupported_target(self):
        conv = Converter()
        src_file = self.dir_path / "test.docx"
        src_file.touch()

        _, success, err, dur = process_single_file(conv, src_file, "MP4")
        self.assertFalse(success)
        self.assertIn("Target MP4 not supported for DOCX", err)
        self.assertGreaterEqual(dur, 0.0)

    def test_process_single_file_same_format(self):
        conv = Converter()
        src_file = self.dir_path / "test.png"
        src_file.touch()

        _, success, msg, _ = process_single_file(conv, src_file, "PNG")
        self.assertTrue(success)
        self.assertIn("Skipped (Same format)", msg)

    def test_same_format_distinct_destination_copies_file(self):
        conv = Converter()
        src_png = self.dir_path / "icon.png"
        src_png.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        dest_dir = self.dir_path / "copied_dir"

        _, success, err, _ = process_single_file(conv, src_png, "PNG", output_dir=dest_dir)
        self.assertTrue(success)
        self.assertEqual(err, "")
        self.assertTrue((dest_dir / "icon.png").exists())
        self.assertEqual((dest_dir / "icon.png").read_bytes(), src_png.read_bytes())

    def test_process_single_file_with_mock_handler(self):
        conv = MagicMock()
        conv.formats = {"JPG": ["PNG"]}
        conv.convert_image.return_value = (True, "")

        src_file = self.dir_path / "test.jpg"
        src_file.touch()

        _, success, err, _ = process_single_file(conv, src_file, "PNG", strip_metadata=True)
        self.assertTrue(success)
        self.assertEqual(err, "")
        conv.convert_image.assert_called_once()

    def test_document_staging_preserves_resource_dir(self):
        conv = Converter()
        md_file = self.dir_path / "notes.md"
        md_file.write_text("# Notes\n![img](sub/img.png)")
        out_dir = self.dir_path / "custom_out"
        out_dir.mkdir()

        with patch.object(conv, "convert_markdown") as mock_conv_md:
            mock_conv_md.return_value = (True, "")
            process_single_file(conv, md_file, "PDF", output_dir=str(out_dir))
            self.assertTrue(mock_conv_md.called)
            self.assertEqual(mock_conv_md.call_args[1].get("resource_dir"), self.dir_path)

    def test_process_single_file_staging_prevents_sibling_clobbering(self):
        conv = Converter()

        src_dir = self.dir_path / "src"
        src_dir.mkdir()
        out_dir = self.dir_path / "out"
        out_dir.mkdir()

        src_file = src_dir / "photo.jpg"
        src_file.write_bytes(b"original jpg content")

        sibling_file = src_dir / "photo.png"
        sibling_file.write_bytes(b"precious sibling content")

        def mock_convert_image(source, target_ext, **kwargs):
            out_p = source.with_suffix(f".{target_ext.lower()}")
            out_p.write_bytes(b"converted png data")
            return True, ""

        with patch.object(conv, "convert_image", side_effect=mock_convert_image):
            _, success, _, _ = process_single_file(
                conv, src_file, "PNG", output_dir=out_dir
            )
            self.assertTrue(success)
            self.assertTrue(sibling_file.exists())
            self.assertEqual(sibling_file.read_bytes(), b"precious sibling content")

            dest_file = out_dir / "photo.png"
            self.assertTrue(dest_file.exists())
            self.assertEqual(dest_file.read_bytes(), b"converted png data")

    def test_process_batch_discovery_and_cache(self):
        conv = MagicMock()
        conv.formats = {"JPG": ["PNG"]}
        conv.convert_image.return_value = (True, "")

        f1 = self.dir_path / "1.jpg"
        f2 = self.dir_path / "2.jpg"
        f_other = self.dir_path / "readme.txt"
        f1.write_bytes(b"image 1")
        f2.write_bytes(b"image 2")
        f_other.write_bytes(b"text")

        def mock_get_char():
            return "1"

        res = process(
            conv=conv,
            console=self.console,
            get_char=mock_get_char,
            source_formats=["JPG"],
            target_format="PNG",
            paths=[str(self.dir_path)],
            overwrite=True,
            use_cache=False,
            interactive=False,
        )

        self.assertEqual(len(res), 2)
        out_names = [p.name for p in res]
        self.assertIn("1.png", out_names)
        self.assertIn("2.png", out_names)

    def test_batch_converts_when_cache_cannot_open(self):
        src = self.dir_path / "photo.jpg"
        src.touch()
        conv = Converter()
        with patch("customs.cache.CacheManager", side_effect=OSError("cache unavailable")), \
             patch.object(conv, "prepare_conversion", return_value=True), \
             patch.object(conv, "convert_image", return_value=(True, "")) as convert:
            result = process(conv, self.console, None, ["JPG"], "PNG", [src], interactive=False)
        convert.assert_called_once()
        self.assertEqual(result, [src.with_suffix(".png")])

    def test_batch_stem_collision_disambiguation(self):
        conv = Converter()

        img1 = self.dir_path / "graphic.jpg"
        img2 = self.dir_path / "graphic.png"
        img1.write_bytes(b"jpg content")
        img2.write_bytes(b"png content")

        out_dir = self.dir_path / "output_webp"
        out_dir.mkdir()

        def fake_convert_image(source, target_ext, **kwargs):
            out_p = kwargs.get("output_file")
            if not out_p:
                out_p = source.with_suffix(f".{target_ext.lower()}")
            out_p.write_bytes(b"webp data")
            return True, ""

        with patch.object(conv, "prepare_conversion", return_value=True), \
             patch.object(conv, "convert_image", side_effect=fake_convert_image):
            converted = conv.process(
                source_formats=["JPG", "PNG"],
                target_format="WEBP",
                paths=[str(self.dir_path)],
                output_dir=str(out_dir),
                interactive=False,
            )
            self.assertEqual(len(converted), 2)
            out_names = {Path(p).name for p in converted}
            self.assertIn("graphic_jpg.webp", out_names)
            self.assertIn("graphic_png.webp", out_names)

    def test_batch_second_order_stem_collision_disambiguation(self):
        conv = Converter()

        img1 = self.dir_path / "asset.jpg"
        img2 = self.dir_path / "asset.png"
        img3 = self.dir_path / "asset_jpg.png"
        img1.write_bytes(b"jpg content")
        img2.write_bytes(b"png content")
        img3.write_bytes(b"asset_jpg png content")

        out_dir = self.dir_path / "output_png"
        out_dir.mkdir()

        def fake_convert_image(source, target_ext, **kwargs):
            out_p = kwargs.get("output_file")
            if not out_p:
                out_p = source.with_suffix(f".{target_ext.lower()}")
            out_p.write_bytes(b"png data")
            return True, ""

        with patch.object(conv, "prepare_conversion", return_value=True), \
             patch.object(conv, "convert_image", side_effect=fake_convert_image):
            converted = conv.process(
                source_formats=["JPG", "PNG"],
                target_format="PNG",
                paths=[str(self.dir_path)],
                output_dir=str(out_dir),
                interactive=False,
            )
            self.assertEqual(len(converted), 3)
            out_names = {Path(p).name for p in converted}
            self.assertEqual(len(out_names), 3)
            self.assertIn("asset_jpg.png", out_names)
            self.assertIn("asset_png.png", out_names)
            self.assertIn("asset_jpg_1.png", out_names)

    def test_collision_policy_skip(self):
        conv = MagicMock()
        conv.formats = {"JPG": ["PNG"]}

        src_file = self.dir_path / "photo.jpg"
        existing_out = self.dir_path / "photo.png"
        src_file.write_bytes(b"jpg content")
        existing_out.write_bytes(b"existing png content")

        res = process(
            conv=conv,
            console=self.console,
            get_char=lambda: "s",
            source_formats=["JPG"],
            target_format="PNG",
            paths=[str(src_file)],
            overwrite=False,
            skip=True,
            use_cache=False,
            interactive=False,
        )

        self.assertEqual(res, [])
        self.assertEqual(existing_out.read_bytes(), b"existing png content")
        conv.convert_image.assert_not_called()

    def test_collision_policy_overwrite(self):
        conv = MagicMock()
        conv.formats = {"JPG": ["PNG"]}

        src_file = self.dir_path / "photo.jpg"
        existing_out = self.dir_path / "photo.png"
        src_file.write_bytes(b"jpg content")
        existing_out.write_bytes(b"old content")

        def mock_convert(src, target_ext, **kwargs):
            existing_out.write_bytes(b"new overwritten content")
            return True, ""

        conv.convert_image.side_effect = mock_convert

        res = process(
            conv=conv,
            console=self.console,
            get_char=lambda: "o",
            source_formats=["JPG"],
            target_format="PNG",
            paths=[str(src_file)],
            overwrite=True,
            skip=False,
            use_cache=False,
            interactive=False,
        )

        self.assertEqual(len(res), 1)
        self.assertEqual(res[0], existing_out)
        self.assertEqual(existing_out.read_bytes(), b"new overwritten content")

    def test_pdf_ocr_batch_output_discovery(self):
        conv = MagicMock()
        conv.formats = {"PDF": ["TXT", "MD", "DOCX", "JPG", "PNG"]}

        src_pdf = self.dir_path / "scan.pdf"
        src_pdf.write_bytes(b"%PDF-1.4 dummy")
        expected_txt = self.dir_path / "scan.txt"

        def mock_convert_pdf(src, target_ext, **kwargs):
            expected_txt.write_text("Extracted OCR text")
            return True, ""

        conv.convert_pdf.side_effect = mock_convert_pdf

        res = process(
            conv=conv,
            console=self.console,
            get_char=lambda: "1",
            source_formats=["PDF"],
            target_format="TXT",
            paths=[str(src_pdf)],
            overwrite=True,
            use_cache=False,
            interactive=False,
            ocr=True,
        )

        self.assertEqual(len(res), 1)
        self.assertEqual(res[0], expected_txt)
        self.assertTrue(expected_txt.exists())

    def test_large_noninteractive_batch_never_reads_input(self):
        conv = Converter()
        files = [self.dir_path / f"photo{i}.png" for i in range(51)]
        for f in files:
            f.touch()
        prompt = MagicMock(side_effect=AssertionError("Unexpected prompt"))
        with patch.object(conv, "prepare_conversion", return_value=True), \
             patch("customs.file_process.process_single_file", side_effect=lambda c, f, *a: (f.name, True, "", 0)), \
             patch("customs.file_process.FAILED_RUN_FILE", self.dir_path / "failed.json"):
            outputs = process(
                conv, self.console, prompt, ["PNG"], "JPG", files,
                interactive=False, use_cache=False, jobs=2,
            )
        self.assertEqual(len(outputs), 51)
        prompt.assert_not_called()

    def test_noninteractive_collision_defaults_to_preserving_outputs(self):
        conv = Converter()
        src = self.dir_path / "photo.png"
        src.write_bytes(b"source")
        dst = src.with_suffix(".jpg")
        dst.write_bytes(b"original")
        prompt = MagicMock(side_effect=AssertionError("Unexpected prompt"))
        with patch("customs.file_process.process_single_file") as convert_fn, \
             patch("customs.file_process.FAILED_RUN_FILE", self.dir_path / "failed.json"):
            result = process(
                conv, self.console, prompt, ["PNG"], "JPG", [src],
                interactive=False, use_cache=False,
            )
        self.assertEqual(result, [])
        self.assertEqual(dst.read_bytes(), b"original")
        convert_fn.assert_not_called()
        prompt.assert_not_called()

    def test_saved_retry_preserves_all_conversion_settings(self):
        from customs.file_process import retry_options

        src = self.dir_path / "audio.wav"
        src.touch()
        options = dict(
            fps="30", bitrate="192k", md_pdf_mode="raw", strip_metadata=True,
            use_cache=False, ocr=True, stt=True, model="turbo", language="zh",
            hwaccel="none", dpi=150,
        )
        with patch("customs.file_process.FAILED_RUN_FILE", self.dir_path / "failed.json"):
            save_failed_run([src], ["WAV"], "TXT", **options)
            self.assertEqual(retry_options(load_failed_run()), options)
        legacy = retry_options({"fps": "60"})
        self.assertEqual(legacy["fps"], "60")
        self.assertEqual(legacy["model"], "base")
        self.assertEqual(legacy["hwaccel"], "auto")
        self.assertFalse(legacy["stt"])

    def test_immediate_retry_preserves_model_language_dpi_and_acceleration(self):
        conv = Converter()
        src = self.dir_path / "audio.wav"
        src.touch()
        with patch.object(conv, "prepare_conversion", return_value=True), \
             patch("customs.file_process.process_single_file", side_effect=[(src.name, False, "failed", 0), (src.name, True, "", 0)]) as convert_fn, \
             patch("customs.file_process.sys.stdin.isatty", return_value=True), \
             patch("customs.file_process.FAILED_RUN_FILE", self.dir_path / "failed.json"):
            outputs = process(
                conv, self.console, lambda _: "y", ["WAV"], "TXT", [src],
                interactive=True, use_cache=False, stt=True, model="tiny",
                language="es", hwaccel="none", dpi=150,
            )
        self.assertEqual(len(outputs), 1)
        self.assertEqual(convert_fn.call_count, 2)
        for call in convert_fn.call_args_list:
            self.assertEqual(call.args[7:], (False, True, "tiny", "es", "none", 150))

    def test_executor_propagates_request_context_and_cancels(self):
        cancel_evt = threading.Event()
        set_request_context("req_pool_123", cancel_evt)

        observed_req_ids = []

        def fake_worker(conv, f, *args, **kwargs):
            observed_req_ids.append(CURRENT_REQUEST_ID.get())
            return (f.name, True, "", 0.01)

        f1 = self.dir_path / "f1.txt"
        f1.touch()
        conv = Converter()

        try:
            with patch("convergent.Converter.prepare_conversion", return_value=True), \
                 patch("customs.file_process.process_single_file", side_effect=fake_worker):
                file_process.process(
                    conv, self.console, None, ["TXT"], "PDF", [str(f1)],
                    overwrite=True, interactive=False,
                )
            self.assertEqual(observed_req_ids, ["req_pool_123"])
        finally:
            set_request_context(None, None)

    @unittest.skipUnless(
        bool((sys.platform == "darwin" and shutil.which("sips")) or shutil.which("magick") or shutil.which("convert")),
        "ImageMagick or sips required",
    )
    def test_appledouble_ignored_across_discovery_and_batch(self):
        conv = Converter()
        src_dir = self.dir_path / "mixed"
        src_dir.mkdir()
        _make_sample_png(src_dir / "real.png")
        (src_dir / "._real.png").write_bytes(b"\x00\x05\x16\x07" + b"\x00" * 32)
        (src_dir / ".DS_Store").write_bytes(b"ds")

        _, has_dir, exts = shortcut.inspect_paths([str(src_dir)])
        self.assertTrue(has_dir)
        self.assertEqual(exts, {"png"})

        only_ad_dir = self.dir_path / "only_ad"
        only_ad_dir.mkdir()
        (only_ad_dir / "._ghost.mov").write_bytes(b"\x00\x05\x16\x07")
        _, _, ghost_exts = shortcut.inspect_paths([str(only_ad_dir)])
        self.assertEqual(ghost_exts, set())

        out_dir = self.dir_path / "out_jpg"
        with patch.object(conv, "prepare_conversion", return_value=True):
            converted = conv.process(
                ["PNG"], "JPG", [str(src_dir)],
                output_dir=str(out_dir), overwrite=True, interactive=False, use_cache=False,
            )
        self.assertEqual(len(converted), 1)
        self.assertTrue((out_dir / "real.jpg").exists())
        self.assertFalse((out_dir / "._real.jpg").exists())

    @unittest.skipUnless(bool(shutil.which("magick")), "ImageMagick required")
    def test_case_insensitive_same_file_no_false_collision_and_strip_metadata_real(self):
        conv = Converter()
        src = self.dir_path / "IMG_1288.JPG"
        subprocess.run(
            ["magick", "-size", "64x64", "xc:red", "-set", "exif:ImageDescription", "Secret", str(src)],
            check=True,
            capture_output=True,
        )
        prompt = MagicMock(side_effect=AssertionError("Should not prompt collision on same file"))
        success_map = {}
        with patch("customs.file_process.FAILED_RUN_FILE", self.dir_path / "failed.json"):
            outputs = process(
                conv,
                self.console,
                prompt,
                ["JPG"],
                "JPG",
                [src],
                strip_metadata=True,
                interactive=True,
                use_cache=False,
                success_map=success_map,
            )
        prompt.assert_not_called()
        self.assertEqual(len(outputs), 1)
        self.assertEqual(success_map, {})
        self.assertEqual([p.name for p in self.dir_path.iterdir()], ["IMG_1288.JPG"])
        exif = subprocess.run(
            ["magick", "identify", "-format", "%[exif:ImageDescription]", str(src)],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(exif.stdout.strip(), "")

    @unittest.skipUnless(bool(shutil.which("magick")), "ImageMagick required")
    def test_keep_all_saves_duplicate_outputs_without_deleting_on_cleanup(self):
        conv = Converter()
        src_dir = self.dir_path / "src"
        dest_dir = self.dir_path / "dest"
        src_dir.mkdir()
        dest_dir.mkdir()

        src1 = src_dir / "IMG_1288.JPG"
        src2 = src_dir / "IMG_1289.JPG"
        subprocess.run(["magick", "-size", "64x64", "xc:red", str(src1)], check=True, capture_output=True)
        subprocess.run(["magick", "-size", "64x64", "xc:green", str(src2)], check=True, capture_output=True)

        existing1 = dest_dir / "IMG_1288.jpg"
        existing2 = dest_dir / "IMG_1289.jpg"
        existing1.write_bytes(b"existing-1")
        existing2.write_bytes(b"existing-2")

        chars = ["K"]
        with patch("customs.file_process.FAILED_RUN_FILE", self.dir_path / "failed.json"):
            outputs = process(
                conv,
                self.console,
                lambda _="": chars.pop(0),
                ["JPG"],
                "JPG",
                [src1, src2],
                output_dir=str(dest_dir),
                interactive=True,
                use_cache=False,
            )

        self.assertEqual(existing1.read_bytes(), b"existing-1")
        self.assertEqual(existing2.read_bytes(), b"existing-2")
        dup1 = dest_dir / "IMG_1288 (1).jpg"
        dup2 = dest_dir / "IMG_1289 (1).jpg"
        self.assertTrue(dup1.exists())
        self.assertTrue(dup2.exists())
        self.assertGreater(dup1.stat().st_size, 0)
        self.assertGreater(dup2.stat().st_size, 0)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(sorted(p.name for p in src_dir.iterdir()), ["IMG_1288.JPG", "IMG_1289.JPG"])

    @unittest.skipUnless(bool(shutil.which("magick")), "ImageMagick required")
    def test_keep_both_same_folder_different_source_ext_saves_file_real(self):
        conv = Converter()
        existing = self.dir_path / "IMG_1300.jpg"
        existing.write_bytes(b"existing-jpg")
        src_png = self.dir_path / "IMG_1300.PNG"
        subprocess.run(["magick", "-size", "48x48", "xc:blue", str(src_png)], check=True, capture_output=True)

        chars = ["k"]
        with patch("customs.file_process.FAILED_RUN_FILE", self.dir_path / "failed.json"):
            outputs = process(
                conv,
                self.console,
                lambda _="": chars.pop(0),
                ["PNG"],
                "JPG",
                [src_png],
                interactive=True,
                use_cache=False,
            )

        self.assertEqual(existing.read_bytes(), b"existing-jpg")
        dup = self.dir_path / "IMG_1300 (1).jpg"
        self.assertTrue(dup.exists())
        self.assertGreater(dup.stat().st_size, 0)
        self.assertEqual(outputs, [dup])

    def test_distinct_dest_staging_symlinks_cross_format_and_copies_same_format(self):
        conv = Converter()
        src_dir = self.dir_path / "src"
        out_dir = self.dir_path / "out"
        src_dir.mkdir()
        out_dir.mkdir()

        src_mov = src_dir / "big.mov"
        src_mov.write_bytes(b"mov-data")
        observed_cross = {}

        def fake_convert_video(staged_src, target_ext, **kwargs):
            observed_cross["is_symlink"] = staged_src.is_symlink()
            observed_cross["resolved"] = staged_src.resolve()
            staged_src.with_suffix(".mp4").write_bytes(b"mp4-data")
            return True, ""

        with patch.object(conv, "convert_video", side_effect=fake_convert_video):
            _, ok, err, _ = process_single_file(conv, src_mov, "MP4", output_dir=out_dir)
        self.assertTrue(ok, err)
        self.assertTrue(observed_cross["is_symlink"])
        self.assertEqual(observed_cross["resolved"], src_mov.resolve())
        self.assertEqual((out_dir / "big.mp4").read_bytes(), b"mp4-data")

        src_jpg = src_dir / "photo.jpg"
        src_jpg.write_bytes(b"original-jpg")
        observed_same = {}

        def fake_convert_image(staged_src, target_ext, **kwargs):
            observed_same["is_symlink"] = staged_src.is_symlink()
            staged_src.write_bytes(b"stripped-jpg")
            return True, ""

        with patch.object(conv, "convert_image", side_effect=fake_convert_image):
            _, ok, err, _ = process_single_file(conv, src_jpg, "JPG", strip_metadata=True, output_dir=out_dir)
        self.assertTrue(ok, err)
        self.assertFalse(observed_same["is_symlink"])
        self.assertEqual(src_jpg.read_bytes(), b"original-jpg")
        self.assertEqual((out_dir / "photo.jpg").read_bytes(), b"stripped-jpg")


class TestRunCommand(unittest.TestCase):
    def test_run_command_stdin_devnull(self):
        success, _ = run_command(["cat"])
        self.assertTrue(success)

    def test_run_command_stderr_tail_truncation(self):
        long_message = "A" * 2000
        cmd = [sys.executable, "-c", f"import sys; sys.stderr.write('{long_message}'); sys.exit(1)"]
        success, err = run_command(cmd)
        self.assertFalse(success)
        self.assertLessEqual(len(err), 1500)
        self.assertEqual(err, "A" * 1500)

    def test_run_command_timeout_kills_process(self):
        ok, err = run_command([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.1)
        self.assertFalse(ok)
        self.assertIn("timed out", err.lower())

    def test_run_command_tolerates_non_utf8_output(self):
        cmd = [sys.executable, "-c", "import sys; sys.stderr.buffer.write(b'\\xfe\\xff\\x00H\\x00i'); sys.exit(0)"]
        ok, _ = run_command(cmd)
        self.assertTrue(ok)

        code, _, stderr = run_command_output(cmd)
        self.assertEqual(code, 0)
        self.assertIn("\ufffd", stderr)

    def test_request_scoped_cancellation_preserves_concurrent_requests(self):
        proc_a = MagicMock()
        proc_b = MagicMock()

        cancel_evt_a = threading.Event()
        set_request_context("req_A", cancel_evt_a)
        _REQUEST_PROCESSES["req_A"].add(proc_a)

        cancel_evt_b = threading.Event()
        set_request_context("req_B", cancel_evt_b)
        _REQUEST_PROCESSES["req_B"].add(proc_b)

        try:
            terminate_active_processes(request_id="req_A")
            proc_a.terminate.assert_called_once()
            proc_a.kill.assert_called_once()
            proc_b.terminate.assert_not_called()
            proc_b.kill.assert_not_called()
        finally:
            _REQUEST_PROCESSES.clear()
            set_request_context(None, None)


if __name__ == "__main__":
    unittest.main()
