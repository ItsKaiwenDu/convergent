import asyncio
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if importlib.util.find_spec("mcp") is None:
    raise unittest.SkipTest("Optional MCP SDK is not installed; run make mcp-setup")

from mcp import StdioServerParameters
from mcp.client.session import ClientSession
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server.server import (
    _relocate_output,
    _sanitize_mcp_error,
    _write_manifest_durable,
    combine,
    compress,
    convert,
    decompress,
    extract_audio,
    list_supported_formats,
    mcp,
    ocr,
    pdf_to_images,
    resize,
    split,
    stt,
)


class TestMCPFormatListingAndSchemas(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_list_supported_formats_categories_filters_and_errors(self):
        res = list_supported_formats()
        self.assertIn("source_formats", res)
        self.assertIn("categories", res)
        self.assertIn("format_mapping", res)
        self.assertNotIn("dependencies", res)
        self.assertIn("JPG", res["source_formats"])
        jpg_group_targets = next(
            targets for key, targets in res["format_mapping"].items() if "JPG" in key.split(",")
        )
        self.assertIn("PNG", jpg_group_targets)
        self.assertLess(len(res["format_mapping"]), len(res["source_formats"]))

        cats = res["categories"]
        for expected_cat in ("image", "video", "audio", "document"):
            self.assertIn(expected_cat, cats)
        self.assertNotIn("2", cats)

        for absent in ("XLSX", "TYP", "EPUB"):
            self.assertNotIn(absent, res["source_formats"])
        self.assertIn("PDF", res["source_formats"])
        self.assertIn("PNG", res["source_formats"])

        res_cat = list_supported_formats(category="image")
        self.assertEqual(res_cat["category"], "image")
        self.assertIn("JPG", res_cat["source_formats"])
        self.assertIn("ARW", res_cat["source_formats"])
        self.assertIn("DNG", res_cat["source_formats"])
        self.assertIn("HEIF", res_cat["source_formats"])

        res_cat5 = list_supported_formats(category="5")
        self.assertEqual(res_cat5.get("category"), "document")
        self.assertIn("PDF", res_cat5.get("source_formats", []))

        res_fmt = list_supported_formats(source_format="PNG")
        self.assertEqual(res_fmt["source_format"], "PNG")
        self.assertIn("JPG", res_fmt["target_formats"])

        res_jpeg = list_supported_formats(source_format="jpeg")
        self.assertEqual(res_jpeg.get("source_format"), "JPG")
        self.assertIn("PNG", res_jpeg.get("target_formats", []))

        res_match = list_supported_formats(category="image", source_format="PNG")
        self.assertEqual(res_match["category"], "image")
        self.assertEqual(res_match["source_format"], "PNG")
        self.assertIn("JPG", res_match["target_formats"])

        res_bad_fmt = list_supported_formats(source_format="NOTAFMT")
        self.assertFalse(res_bad_fmt["success"])
        self.assertIn("not a recognized source format", res_bad_fmt["error"])

        res_bad_cat = list_supported_formats(category="notacat")
        self.assertFalse(res_bad_cat["success"])
        self.assertIn("not recognized", res_bad_cat["error"])

        res_mismatch = list_supported_formats(category="audio", source_format="PNG")
        self.assertFalse(res_mismatch["success"])
        self.assertIn("does not belong to category 'audio'", res_mismatch["error"])

    def test_list_supported_formats_include_dependencies(self):
        models_dir = self.dir_path / "whisper_models"
        models_dir.mkdir()
        (models_dir / "ggml-base.bin").write_bytes(b"model")
        (models_dir / "ggml-tiny.bin").write_bytes(b"model")
        (models_dir / "ggml-small.tmp").write_bytes(b"partial")

        with patch("modules.stt.MODELS_DIR", models_dir), \
             patch("modules.ocr.HAS_MACOS_VISION", True), \
             patch("modules.stt.find_whisper_binary", return_value="/opt/homebrew/bin/whisper-cli"), \
             patch("shutil.which", side_effect=lambda cmd: f"/usr/bin/{cmd}" if cmd in ("ffmpeg", "ffprobe", "gs", "magick") else None):
            res = list_supported_formats(include_dependencies=True)

        self.assertIn("dependencies", res)
        deps = res["dependencies"]
        self.assertTrue(deps["macos_vision"])
        self.assertEqual(deps["whisper_models"], ["base", "tiny"])
        self.assertTrue(deps["binaries"]["ffmpeg"])
        self.assertTrue(deps["binaries"]["ffprobe"])
        self.assertTrue(deps["binaries"]["gs"])
        self.assertTrue(deps["binaries"]["magick"])
        self.assertTrue(deps["binaries"]["whisper"])
        self.assertFalse(deps["binaries"]["tesseract"])

    def test_mcp_schemas_strip_titles_have_enums_and_case_insensitive_validation(self):
        def has_title_key(obj):
            if isinstance(obj, dict):
                if "title" in obj:
                    return True
                return any(has_title_key(v) for v in obj.values())
            if isinstance(obj, list):
                return any(has_title_key(item) for item in obj)
            return False

        async def check_schemas_and_calls():
            tools = await mcp.list_tools()
            by_name = {t.name: t for t in tools}

            for t in tools:
                self.assertFalse(
                    has_title_key(t.inputSchema),
                    f"Tool {t.name} inputSchema still contains 'title': {t.inputSchema}",
                )

            self.assertEqual(
                by_name["pdf_to_images"].inputSchema["properties"]["target_format"]["enum"],
                ["JPG", "PNG", "TIF", "BMP"],
            )
            self.assertEqual(
                by_name["extract_audio"].inputSchema["properties"]["target_format"]["enum"],
                ["MP3", "WAV", "AAC", "FLAC", "M4A", "OGG"],
            )
            self.assertEqual(
                by_name["ocr"].inputSchema["properties"]["target_format"]["enum"],
                ["TXT", "MD", "DOCX", "PDF"],
            )
            self.assertEqual(
                by_name["stt"].inputSchema["properties"]["target_format"]["enum"],
                ["TXT", "SRT", "VTT", "MD"],
            )
            self.assertEqual(
                by_name["compress"].inputSchema["properties"]["format"]["enum"],
                ["ZIP", "TAR", "TAR.GZ", "TAR.BZ2", "TAR.XZ", "TAR.ZST", "7Z", "RAR"],
            )
            self.assertEqual(
                by_name["split"].inputSchema["properties"]["frame_format"]["enum"],
                ["png", "jpg"],
            )
            cat_any_of = by_name["list_supported_formats"].inputSchema["properties"]["category"]["anyOf"]
            self.assertEqual(cat_any_of[0]["enum"], ["image", "video", "audio", "document"])

            res_cat = await mcp.call_tool("list_supported_formats", {"category": "IMAGE"})
            self.assertEqual(len(res_cat), 1)
            raw_text = res_cat[0].text
            self.assertNotIn("\n  ", raw_text)
            self.assertEqual(json.loads(raw_text)["category"], "image")

            res_cat_num = await mcp.call_tool("list_supported_formats", {"category": "5"})
            self.assertEqual(json.loads(res_cat_num[0].text)["category"], "document")

            dummy_pdf = self.dir_path / "s.pdf"
            dummy_pdf.write_bytes(b"%PDF-1.4\n")
            dummy_txt = self.dir_path / "n.txt"
            dummy_txt.write_text("hi", encoding="utf-8")
            dummy_img = self.dir_path / "p.png"
            dummy_img.write_bytes(b"png")
            dummy_aud = self.dir_path / "a.wav"
            dummy_aud.write_bytes(b"wav")

            with patch("mcp_server.server.convert", return_value={"success": True, "converted_files": [str(dummy_txt)]}) as mock_cc:
                await mcp.call_tool("ocr", {"input_path": str(dummy_img), "target_format": "txt"})
                self.assertEqual(mock_cc.call_args[1]["target_format"], "TXT")

                await mcp.call_tool("stt", {"input_path": str(dummy_aud), "target_format": "srt"})
                self.assertEqual(mock_cc.call_args[1]["target_format"], "SRT")

            with patch("mcp_server.server.conv.compress", return_value=(True, "", self.dir_path / "out.tar.gz")) as mock_comp:
                res_comp = await mcp.call_tool(
                    "compress",
                    {"file_paths": [str(dummy_txt)], "output_name": "out.tgz", "format": "tgz", "output_dir": str(self.dir_path)},
                )
                self.assertEqual(mock_comp.call_args[1]["format_choice"], "TAR.GZ")
                self.assertTrue(json.loads(res_comp[0].text)["success"])

            with patch("mcp_server.server.convert", return_value={"success": False, "error": "missing"}):
                res_p2i = await mcp.call_tool("pdf_to_images", {"pdf_path": str(dummy_pdf), "target_format": "jpeg"})
                self.assertFalse(json.loads(res_p2i[0].text)["success"])

            self.assertIn("isError=true", mcp.instructions)
            self.assertIn("OCR", convert.__doc__)
            self.assertIn("pdf_to_images", convert.__doc__)
            self.assertIn("Ghostscript", resize.__doc__)

        asyncio.run(check_schemas_and_calls())

    def test_mcp_strict_arg_validation_rejects_typos(self):
        async def check_typo_rejection():
            tool = mcp._tool_manager.get_tool("convert")
            with self.assertRaises((ValueError, ToolError)) as cm:
                await tool.run({
                    "input_path": str(self.dir_path / "test.png"),
                    "target_format": "JPG",
                    "overwite": False,
                })
            self.assertIn("Unexpected argument(s)", str(cm.exception))
            self.assertIn("overwite", str(cm.exception))

        asyncio.run(check_typo_rejection())

    def test_console_stderr_mode_enabled(self):
        from customs.console import console

        self.assertEqual(console.file, sys.stderr)

    def test_stdout_cleanliness_during_conversion(self):
        from customs.console import console

        src_file = self.dir_path / "sample.txt"
        src_file.write_text("Hello MCP")

        stdout_buf = io.StringIO()
        with patch("sys.stdout", stdout_buf):
            console.print("Diagnostic test message")
            convert(
                input_path=str(src_file),
                target_format="MD",
                overwrite=True,
            )

        self.assertEqual(stdout_buf.getvalue(), "", "sys.stdout must remain strictly clean for JSON-RPC messages!")


class TestMCPConvertAndRelocation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_convergent_convert_nonexistent_file(self):
        res = convert(
            input_path=str(self.dir_path / "nonexistent.jpg"),
            target_format="PNG",
        )
        self.assertFalse(res["success"])
        self.assertIn("Input path does not exist", res["error"])
        self.assertEqual(res["converted_files"], [])

    def test_convergent_convert_success_and_output_relocation(self):
        src_file = self.dir_path / "input.jpg"
        src_file.write_bytes(b"image")
        dest_dir = self.dir_path / "output_folder"

        dummy_out = self.dir_path / "input.png"
        dummy_out.write_bytes(b"converted_png")

        with patch("mcp_server.server.conv.process") as mock_process:
            mock_process.return_value = [dummy_out]
            res = convert(
                input_path=str(src_file),
                target_format="PNG",
                output_path=str(dest_dir),
                overwrite=True,
            )

            self.assertTrue(res["success"])
            self.assertEqual(res["count"], 1)
            expected_dest_file = dest_dir / "input.png"
            self.assertTrue(expected_dest_file.exists())
            self.assertEqual(res["converted_files"], [str(expected_dest_file.resolve())])

    def test_relocation_preserves_existing_file_directory_and_symlink(self):
        for kind in ("file", "directory", "symlink"):
            with self.subTest(kind=kind):
                folder = self.dir_path / kind
                folder.mkdir()
                src = folder / "input.jpg"
                src.touch()
                output = folder / ("input_images" if kind == "directory" else "input.png")
                if kind == "directory":
                    output.mkdir()
                    (output / "page.png").write_bytes(b"new")
                else:
                    output.write_bytes(b"new")
                destination = folder / "dest"
                destination.mkdir()
                existing = destination / output.name
                if kind == "directory":
                    existing.mkdir()
                    (existing / "keep.txt").write_bytes(b"old")
                elif kind == "symlink":
                    existing.symlink_to(folder / "missing.png")
                else:
                    existing.write_bytes(b"old")
                with patch("mcp_server.server.conv.process", return_value=[output]):
                    result = convert(str(src), "PNG", output_path=str(destination), overwrite=False)
                self.assertFalse(result["success"])
                self.assertIn("Destination already exists", result["error"])
                self.assertTrue(output.exists())
                if kind == "directory":
                    self.assertEqual((existing / "keep.txt").read_bytes(), b"old")
                elif kind == "symlink":
                    self.assertTrue(existing.is_symlink())
                else:
                    self.assertEqual(existing.read_bytes(), b"old")

    def test_explicit_output_filename_respects_overwrite(self):
        src = self.dir_path / "input.jpg"
        src.touch()
        output = src.with_suffix(".png")
        destination = self.dir_path / "chosen.png"
        destination.write_bytes(b"old")
        for overwrite in (False, True):
            output.write_bytes(b"new")
            with patch("mcp_server.server.conv.process", return_value=[output]):
                result = convert(str(src), "PNG", output_path=str(destination), overwrite=overwrite)
            self.assertEqual(result["success"], overwrite)
            self.assertEqual(destination.read_bytes(), b"new" if overwrite else b"old")

    def test_relocation_checks_all_conflicts_before_moving_any_output(self):
        src = self.dir_path / "input.jpg"
        src.touch()
        outputs = [self.dir_path / f"{name}.png" for name in ("a", "b")]
        for out in outputs:
            out.write_bytes(b"new")
        destination = self.dir_path / "dest"
        destination.mkdir()
        (destination / "b.png").write_bytes(b"old")
        with patch("mcp_server.server.conv.process", return_value=outputs):
            result = convert(str(src), "PNG", output_path=str(destination), overwrite=False)
        self.assertFalse(result["success"])
        self.assertTrue(all(out.exists() for out in outputs))
        self.assertFalse((destination / "a.png").exists())

    def test_no_overwrite_relocation_handles_new_conflict_after_preflight(self):
        source = self.dir_path / "new.png"
        destination = self.dir_path / "existing.png"
        source.write_bytes(b"new")
        destination.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            _relocate_output(source, destination, overwrite=False)
        self.assertEqual(source.read_bytes(), b"new")
        self.assertEqual(destination.read_bytes(), b"keep")

    def test_no_overwrite_relocation_moves_file_and_directory_without_conflicts(self):
        for is_directory in (False, True):
            source = self.dir_path / ("pages" if is_directory else "photo.png")
            if is_directory:
                source.mkdir()
                (source / "page.png").write_bytes(b"new")
            else:
                source.write_bytes(b"new")
            destination = self.dir_path / "dest" / source.name
            _relocate_output(source, destination, overwrite=False)
            self.assertFalse(source.exists())
            content = destination / "page.png" if is_directory else destination
            self.assertEqual(content.read_bytes(), b"new")

    def test_finding_1_in_place_strip_metadata_copy_safeguard(self):
        source = self.dir_path / "photo.jpg"
        source.write_bytes(b"original_photo_bytes")
        destination = self.dir_path / "output_photo.jpg"

        _relocate_output(source, destination, overwrite=True, original_inputs={source.resolve()})
        self.assertTrue(source.exists(), "Source input file must NEVER be deleted when relocating!")
        self.assertEqual(source.read_bytes(), b"original_photo_bytes")
        self.assertEqual(destination.read_bytes(), b"original_photo_bytes")

    def test_finding_5_error_diagnostics_returned(self):
        src_file = self.dir_path / "bad.txt"
        src_file.write_text("hello")
        res = convert(
            input_path=str(src_file),
            target_format="XYZ",
            overwrite=True,
        )
        self.assertFalse(res["success"])
        self.assertIn("error", res)
        self.assertNotIn("No matching files found", res["error"])

    def test_finding_6_partial_success_reported(self):
        src_dir = self.dir_path / "batch_dir"
        src_dir.mkdir()
        f1 = src_dir / "file1.txt"
        f1.write_text("valid file 1")
        f2 = src_dir / "file2.txt"
        f2.write_text("valid file 2")

        dummy_out = self.dir_path / "file1.pdf"
        dummy_out.write_bytes(b"pdf")

        def mock_process_side_effect(*args, **kwargs):
            failed = kwargs.get("failed_details")
            if failed is not None:
                failed.append({"file": str(f2), "name": f2.name, "error": "Simulated error on file2"})
            return [dummy_out]

        with patch("mcp_server.server.conv.process", side_effect=mock_process_side_effect):
            res = convert(
                input_path=str(src_dir),
                target_format="PDF",
                overwrite=True,
            )
            self.assertTrue(res["success"])
            self.assertTrue(res.get("partial_success"))
            self.assertEqual(len(res.get("failed_files", [])), 1)
            self.assertIn("file2.txt", res["failed_files"][0]["name"])

    def test_cache_custom_output_path_relocation_and_hit(self):
        dummy_src = self.dir_path / "source.jpg"
        dummy_src.write_bytes(b"test jpg source binary")
        custom_out = self.dir_path / "custom_named.png"
        test_db = self.dir_path / "test_cache.sqlite"

        with patch("customs.cache.CACHE_DB_PATH", test_db):
            with patch("mcp_server.server.conv.process") as mock_proc:
                def fake_proc(*args, **kwargs):
                    default_file = self.dir_path / "source.png"
                    default_file.write_bytes(b"generated png data")
                    return [default_file]

                mock_proc.side_effect = fake_proc

                res1 = convert(
                    input_path=str(dummy_src),
                    target_format="PNG",
                    output_path=str(custom_out),
                )
                self.assertTrue(res1["success"])
                self.assertTrue(custom_out.exists())
                self.assertEqual(custom_out.read_bytes(), b"generated png data")

            with patch("mcp_server.server.conv.process") as mock_proc2:
                res2 = convert(
                    input_path=str(dummy_src),
                    target_format="PNG",
                    output_path=str(custom_out),
                )
                self.assertTrue(res2["success"])
                self.assertEqual(
                    [str(Path(p).resolve()) for p in res2["converted_files"]],
                    [str(custom_out.resolve())],
                )
                self.assertFalse(mock_proc2.called)

    def test_convergent_convert_cache_respects_overwrite_false(self):
        test_db = self.dir_path / "test_cache_overwrite.sqlite"
        src = self.dir_path / "source.txt"
        src.write_text("hello cache overwrite", encoding="utf-8")
        custom_out = self.dir_path / "out.md"

        with patch("customs.cache.CACHE_DB_PATH", test_db):
            with patch("mcp_server.server.conv.process") as mock_proc:
                def fake_proc(*args, **kwargs):
                    default_file = self.dir_path / "source.md"
                    default_file.write_text("converted md", encoding="utf-8")
                    return [default_file]

                mock_proc.side_effect = fake_proc

                res1 = convert(
                    input_path=str(src),
                    target_format="MD",
                    output_path=str(custom_out),
                    overwrite=True,
                    use_cache=True,
                )
                self.assertTrue(res1["success"])
                self.assertTrue(custom_out.exists())

            res2 = convert(
                input_path=str(src),
                target_format="MD",
                output_path=str(custom_out),
                overwrite=False,
                use_cache=True,
            )
            self.assertFalse(res2["success"])
            self.assertIn("Destination already exists", res2["error"])

    def test_convergent_convert_manifest_in_new_output_dir_and_deterministic(self):
        in_dir = self.dir_path / "batch_in"
        in_dir.mkdir()
        for i in range(30):
            (in_dir / f"f_{i:02d}.txt").write_text(f"hello {i}", encoding="utf-8")

        new_out_dir = self.dir_path / "brand_new_out"
        self.assertFalse(new_out_dir.exists())

        def fake_process(**kwargs):
            out_dir = Path(kwargs["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            out_files = []
            for i in range(30):
                p = out_dir / f"f_{i:02d}.md"
                p.write_text(f"# hello {i}", encoding="utf-8")
                out_files.append(str(p))
            return out_files

        with patch("mcp_server.server.conv.process", side_effect=fake_process):
            res1 = convert(input_path=str(in_dir), target_format="MD", output_path=str(new_out_dir), use_cache=False)
            self.assertTrue(res1["success"])
            self.assertEqual(res1["count"], 30)
            self.assertTrue(res1["truncated"])
            self.assertEqual(len(res1["converted_files"]), 10)
            manifest1 = Path(res1["manifest_path"])
            self.assertEqual(manifest1.parent, new_out_dir.resolve())
            self.assertEqual(manifest1.name, ".convergent_manifest_converted.json")
            self.assertTrue(manifest1.exists())
            data = json.loads(manifest1.read_text(encoding="utf-8"))
            self.assertEqual(len(data), 30)

            res2 = convert(input_path=str(in_dir), target_format="MD", output_path=str(new_out_dir), use_cache=False)
            self.assertEqual(res2["manifest_path"], res1["manifest_path"])
            manifests = list(new_out_dir.glob(".convergent_manifest_converted*.json"))
            self.assertEqual(len(manifests), 1)

    def test_convergent_convert_same_format_message_and_symlink_output(self):
        png = self.dir_path / "pic.png"
        png.write_bytes(b"png")
        res_same = convert(input_path=str(png), target_format="PNG", use_cache=False)
        self.assertTrue(res_same["success"])
        self.assertEqual(res_same.get("message"), "Skipped (same format as input).")

        real_dir = self.dir_path / "real_target"
        link_dir = self.dir_path / "work_dir"
        real_dir.mkdir()
        link_dir.mkdir()
        real_file = real_dir / "source.txt"
        real_file.write_text("hello")
        sym_file = link_dir / "alias.txt"
        sym_file.symlink_to(real_file)

        res_sym = convert(input_path=str(sym_file), target_format="MD", use_cache=False)
        self.assertTrue(res_sym["success"])
        self.assertEqual(Path(res_sym["converted_files"][0]).parent.resolve(), link_dir.resolve())
        self.assertFalse((real_dir / "source.md").exists())
        self.assertIn("symlink", res_sym.get("note", "").lower())

    def test_sanitize_mcp_error_and_single_failure_dedup(self):
        raw = (
            "FFmpeg failed: Invalid data found when processing input\n"
            "[out#0/mp4 @ 0x7f8b1c004a00] Error opening output file /tmp/.tmp_abc123/out.mp4\n"
            "[vost#0:0/libx264 @ 0x7f8b1c005b00] Could not write header"
        )
        cleaned = _sanitize_mcp_error(raw)
        self.assertIn("FFmpeg failed: Invalid data found", cleaned)
        self.assertNotIn("0x7f8b1c004a00", cleaned)
        self.assertNotIn(".tmp_abc123", cleaned)

        src_file = self.dir_path / "broken.mp4"
        src_file.touch()

        def fake_fail(*args, **kwargs):
            failed = kwargs.get("failed_details")
            if failed is not None:
                failed.append({"file": str(src_file), "name": "broken.mp4", "error": "Line 1 error\nLine 2 detail"})
            return []

        with patch("mcp_server.server.conv.process", side_effect=fake_fail):
            res = convert(input_path=str(src_file), target_format="MP3", overwrite=True, use_cache=False)
        self.assertFalse(res["success"])
        self.assertNotIn("failed_files", res)
        self.assertIn("broken.mp4", res["error"])
        self.assertIn("Line 1 error", res["error"])
        self.assertIn("Line 2 detail", res["error"])

    def test_directory_convert_skips_same_format_and_disambiguates_distinct_sources(self):
        from convergent import Converter

        batch_dir = self.dir_path / "batch_mixed"
        batch_dir.mkdir()
        for i in range(1, 5):
            (batch_dir / f"item_{i:02d}.png").write_bytes(b"png")
        existing_jpg = batch_dir / "item_01.jpg"
        existing_jpg.write_bytes(b"original_jpg")

        converted_calls = []

        def fake_convert_image(self_conv, source, target_ext, **kwargs):
            converted_calls.append(Path(source).name)
            out_p = Path(source).with_suffix(f".{target_ext.lower()}")
            out_p.write_bytes(b"converted_jpg")
            return True, ""

        with patch.object(Converter, "prepare_conversion", return_value=True), \
             patch.object(Converter, "convert_image", fake_convert_image):
            res = convert(
                input_path=str(batch_dir),
                target_format="JPG",
                overwrite=False,
                use_cache=False,
            )

        self.assertTrue(res["success"], msg=res.get("error"))
        self.assertEqual(res["count"], 3)
        self.assertEqual(existing_jpg.read_bytes(), b"original_jpg")
        self.assertFalse((batch_dir / "item_01_png.jpg").exists())
        self.assertFalse((batch_dir / "item_01_jpg.jpg").exists())
        skipped_names = {Path(p).name for p in res.get("skipped_files", [])}
        self.assertEqual(skipped_names, {"item_01.jpg", "item_01.png"})
        self.assertEqual(sorted(converted_calls), ["item_02.png", "item_03.png", "item_04.png"])

        disambig_dir = self.dir_path / "disambig"
        disambig_dir.mkdir()
        (disambig_dir / "a.png").write_bytes(b"png")
        (disambig_dir / "a.webp").write_bytes(b"webp")
        (disambig_dir / "a.jpg").write_bytes(b"orig_jpg")

        with patch.object(Converter, "prepare_conversion", return_value=True), \
             patch.object(Converter, "convert_image", fake_convert_image):
            res_dis = convert(
                input_path=str(disambig_dir),
                target_format="JPG",
                overwrite=False,
                use_cache=False,
            )

        self.assertTrue(res_dis["success"], msg=res_dis.get("error"))
        self.assertEqual(res_dis["count"], 2)
        out_names = {Path(p).name for p in res_dis["converted_files"]}
        self.assertEqual(out_names, {"a_png.jpg", "a_webp.jpg"})
        self.assertEqual([Path(p).name for p in res_dis.get("skipped_files", [])], ["a.jpg"])
        self.assertEqual((disambig_dir / "a.jpg").read_bytes(), b"orig_jpg")

        only_jpg_dir = self.dir_path / "only_jpg"
        only_jpg_dir.mkdir()
        (only_jpg_dir / "x.jpg").write_bytes(b"jpg")
        (only_jpg_dir / "y.jpeg").write_bytes(b"jpeg")
        res_all_same = convert(input_path=str(only_jpg_dir), target_format="JPG", use_cache=False)
        self.assertTrue(res_all_same["success"], msg=res_all_same.get("error"))
        self.assertEqual(res_all_same["count"], 0)
        self.assertEqual(
            {Path(p).name for p in res_all_same.get("skipped_files", [])},
            {"x.jpg", "y.jpeg"},
        )

    def test_convergent_convert_source_format_filter_and_validation(self):
        from convergent import Converter

        mix_dir = self.dir_path / "mix_filter"
        mix_dir.mkdir()
        (mix_dir / "pic.png").write_bytes(b"png")
        (mix_dir / "photo.webp").write_bytes(b"webp")
        (mix_dir / "snap.jpeg").write_bytes(b"jpeg")

        def fake_convert_image(self_conv, source, target_ext, **kwargs):
            out_p = Path(source).with_suffix(f".{target_ext.lower()}")
            out_p.write_bytes(b"converted")
            return True, ""

        res_bad = convert(input_path=str(mix_dir), source_format="NOTAFMT", target_format="JPG")
        self.assertFalse(res_bad["success"])
        self.assertIn("Unsupported source_format", res_bad["error"])

        with patch.object(Converter, "prepare_conversion", return_value=True), \
             patch.object(Converter, "convert_image", fake_convert_image):
            res_png = convert(
                input_path=str(mix_dir),
                source_format="png",
                target_format="JPG",
                use_cache=False,
            )
        self.assertTrue(res_png["success"], msg=res_png.get("error"))
        self.assertEqual(res_png["count"], 1)
        self.assertEqual([Path(p).name for p in res_png["converted_files"]], ["pic.jpg"])
        self.assertFalse((mix_dir / "photo.jpg").exists())

        with patch.object(Converter, "prepare_conversion", return_value=True), \
             patch.object(Converter, "convert_image", fake_convert_image):
            res_jpeg = convert(
                input_path=str(mix_dir),
                source_format="JPEG",
                target_format="BMP",
                use_cache=False,
            )
        self.assertTrue(res_jpeg["success"], msg=res_jpeg.get("error"))
        self.assertEqual({Path(p).name for p in res_jpeg["converted_files"]}, {"pic.bmp", "snap.bmp"})
        self.assertFalse((mix_dir / "photo.bmp").exists())

        res_mismatch = convert(
            input_path=str(mix_dir / "pic.png"),
            source_format="JPG",
            target_format="WEBP",
            use_cache=False,
        )
        self.assertFalse(res_mismatch["success"])
        self.assertIn("does not match source_format 'JPG'", res_mismatch["error"])

    def test_convergent_convert_pdf_ocr_false_warning(self):
        from convergent import Converter

        pdf_file = self.dir_path / "scan.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n")

        def fake_convert_pdf(self_conv, source, target_ext, **kwargs):
            out_p = Path(source).with_suffix(f".{target_ext.lower()}")
            out_p.write_text("extracted text", encoding="utf-8")
            return True, ""

        with patch.object(Converter, "prepare_conversion", return_value=True), \
             patch.object(Converter, "convert_pdf", fake_convert_pdf):
            res_false = convert(
                input_path=str(pdf_file),
                target_format="TXT",
                ocr=False,
                use_cache=False,
            )
            self.assertTrue(res_false["success"], msg=res_false.get("error"))
            self.assertIn("warnings", res_false)
            self.assertTrue(any("ocr=False was overridden" in w for w in res_false["warnings"]))

            res_default = convert(
                input_path=str(pdf_file),
                target_format="TXT",
                use_cache=False,
            )
            self.assertTrue(res_default["success"], msg=res_default.get("error"))
            self.assertNotIn("warnings", res_default)

    def test_convergent_convert_pdf_to_images_note_and_output_directory(self):
        pdf_file = self.dir_path / "slides.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n")
        img_dir = self.dir_path / "slides_images"
        img_dir.mkdir()
        (img_dir / "page_001.png").write_bytes(b"png1")
        (img_dir / "page_002.png").write_bytes(b"png2")

        with patch("mcp_server.server.conv.process", return_value=[img_dir]):
            res = convert(
                input_path=str(pdf_file),
                target_format="PNG",
                use_cache=False,
            )
        self.assertTrue(res["success"])
        self.assertEqual(res["converted_files"], [str(img_dir)])
        self.assertEqual(res.get("output_directory"), str(img_dir))
        self.assertIn("pdf_to_images", res.get("note", ""))
        self.assertIn("2 page image file(s)", res.get("note", ""))

    def test_convergent_convert_preflight_destination_conflict(self):
        src = self.dir_path / "item.jpg"
        src.write_bytes(b"data")
        dest = self.dir_path / "existing.png"
        dest.write_bytes(b"existing_content")

        res = convert(str(src), "PNG", output_path=str(dest), overwrite=False, use_cache=False)
        self.assertFalse(res["success"])
        self.assertIn("Destination already exists", res["error"])
        self.assertEqual(res["converted_files"], [])
        self.assertEqual(dest.read_bytes(), b"existing_content")

    def test_fresh_conversion_reports_cached_false_and_repeat_reports_cached_true(self):
        src_img = self.dir_path / "raw.png"
        src_img.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        out_target = self.dir_path / "fresh_out.jpg"

        def fake_make_out(conv, f, target_fmt, *args, **kwargs):
            out_d = kwargs.get("output_dir") or f.parent
            out_f = Path(out_d) / f"{f.stem}.{target_fmt.lower()}"
            out_f.write_bytes(b"converted-jpg")
            return (f.name, True, "", 0.01)

        with patch("convergent.Converter.prepare_conversion", return_value=True), \
             patch("customs.file_process.process_single_file", side_effect=fake_make_out):
            res1 = convert(
                input_path=str(src_img),
                target_format="JPG",
                output_path=str(out_target),
                overwrite=True,
                use_cache=True,
            )
            self.assertTrue(res1["success"])
            self.assertFalse(res1.get("cached", False))

            res2 = convert(
                input_path=str(src_img),
                target_format="JPG",
                output_path=str(out_target),
                overwrite=True,
                use_cache=True,
            )
            self.assertTrue(res2["success"])
            self.assertTrue(res2.get("cached", False))

    def test_parameter_validations(self):
        src_f = self.dir_path / "test_doc.md"
        src_f.write_text("# Hello")

        res_dpi = convert(str(src_f), "PDF", dpi=0)
        self.assertFalse(res_dpi["success"])
        self.assertIn("positive integer", res_dpi["error"])

        res_mode = convert(str(src_f), "PDF", md_pdf_mode="invalid_engine")
        self.assertFalse(res_mode["success"])
        self.assertIn("Allowed modes", res_mode["error"])

        res_br = convert(str(src_f), "MP3", bitrate="nonsense")
        self.assertFalse(res_br["success"])
        self.assertIn("Invalid bitrate", res_br["error"])

    def test_markdown_mode_case_normalization(self):
        src_md = self.dir_path / "intro.md"
        src_md.write_text("# Welcome")

        with patch("convergent.Converter.prepare_conversion", return_value=True), \
             patch("customs.file_process.process", return_value=["intro.pdf"]):
            res = convert(str(src_md), "PDF", md_pdf_mode="RAW")
            self.assertTrue(res["success"])

        res_bad = convert(str(src_md), "PDF", md_pdf_mode="wkhtmltopdf")
        self.assertFalse(res_bad["success"])
        self.assertIn("Allowed modes: standard, formatted, raw, typst", res_bad["error"])

    def test_stem_collision_batch_cache_hit_on_repeat(self):
        from convergent import Converter
        from customs import file_process

        same_jpg = self.dir_path / "same.jpg"
        same_webp = self.dir_path / "same.webp"
        same_jpg.write_text("fake jpeg content")
        same_webp.write_text("fake webp content")

        out_dir = self.dir_path / "out_collision_test"
        out_dir.mkdir()

        process_count = [0]

        def fake_process_single(conv, f, target_format, *args, **kwargs):
            process_count[0] += 1
            exp_file = kwargs.get("explicit_output_file")
            if not exp_file:
                exp_file = file_process.get_expected_output_path(f, target_format, output_dir=out_dir)
            exp_file.write_text("fake converted png content")
            return exp_file.name, True, "", 0.01

        with patch.object(Converter, "prepare_conversion", return_value=True), \
             patch("customs.file_process.process_single_file", side_effect=fake_process_single):
            res1 = convert(
                input_path=str(self.dir_path), target_format="PNG",
                output_path=str(out_dir), use_cache=True, overwrite=True,
            )
            self.assertEqual(process_count[0], 2)
            self.assertEqual(res1["count"], 2)
            self.assertTrue((out_dir / "same_jpg.png").exists())
            self.assertTrue((out_dir / "same_webp.png").exists())

            process_count[0] = 0
            res2 = convert(
                input_path=str(self.dir_path), target_format="PNG",
                output_path=str(out_dir), use_cache=True, overwrite=True,
            )
            self.assertEqual(process_count[0], 0, "Repeat stem-collision batch should hit cache without re-converting!")
            self.assertEqual(res2["count"], 2)
            self.assertTrue(res2.get("cached", False))

    def test_all_skipped_branch_does_not_mask_failures(self):
        failed_file = self.dir_path / "corrupted.png"
        failed_file.touch()

        def fake_process_with_failures(*args, **kwargs):
            failed_det = kwargs.get("failed_details")
            if failed_det is not None:
                failed_det.append({"file": str(failed_file), "name": "corrupted.png", "error": "Decoding error"})
            return []

        with patch("mcp_server.server.conv.process", side_effect=fake_process_with_failures):
            res = convert(input_path=str(self.dir_path), target_format="JPG", overwrite=False, use_cache=False)
            self.assertFalse(res["success"])
            self.assertEqual(res["count"], 0)
            self.assertTrue(len(res["failed_files"]) > 0)
            self.assertEqual(res["failed_files"][0]["name"], "corrupted.png")

    def test_convergent_convert_fps_zero_rejected(self):
        vid = self.dir_path / "clip.mp4"
        vid.touch()

        res_zero = convert(input_path=str(vid), target_format="GIF", fps=0)
        self.assertFalse(res_zero["success"])
        self.assertIn("Invalid fps", res_zero["error"])

        res_neg = convert(input_path=str(vid), target_format="GIF", fps=-10)
        self.assertFalse(res_neg["success"])
        self.assertIn("Invalid fps", res_neg["error"])

    def test_manifest_fallback_to_tempdir_on_readonly(self):
        readonly_dir = self.dir_path / "readonly_folder"
        readonly_dir.mkdir()
        readonly_dir.chmod(0o555)

        try:
            manifest_path = _write_manifest_durable(["file1.png", "file2.png"], "test_fallback", preferred_dir=readonly_dir)
            self.assertIsNotNone(manifest_path)
            self.assertTrue(
                manifest_path.startswith(tempfile.gettempdir())
                or manifest_path.startswith(str(Path(tempfile.gettempdir()).resolve()))
            )
            manifest_file = Path(manifest_path)
            self.assertTrue(manifest_file.exists())
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            self.assertEqual(data, ["file1.png", "file2.png"])
            manifest_file.unlink(missing_ok=True)
        finally:
            readonly_dir.chmod(0o755)

    def test_output_directory_not_leaking_temp_staging_path(self):
        src_file = self.dir_path / "input.txt"
        src_file.write_text("Hello Convergent")
        custom_out = self.dir_path / "custom_out.pdf"

        def fake_process(*args, **kwargs):
            out_p = Path(kwargs.get("output_dir")) / "input.pdf"
            out_p.touch()
            return [str(out_p)]

        with patch("convergent.Converter.prepare_conversion", return_value=True), \
             patch("convergent.Converter.process", side_effect=fake_process):
            res = convert(
                input_path=str(src_file),
                target_format="PDF",
                output_path=str(custom_out),
                overwrite=True,
                use_cache=False,
            )
            self.assertTrue(res["success"])
            self.assertNotIn("output_directory", res)
            self.assertTrue(custom_out.exists())

        out_sub_dir = self.dir_path / "published_sub"
        out_sub_dir.mkdir()

        def fake_dir_process(*args, **kwargs):
            out_p = out_sub_dir / "input.pdf"
            out_p.touch()
            return [str(out_p)]

        with patch("convergent.Converter.prepare_conversion", return_value=True), \
             patch("convergent.Converter.process", side_effect=fake_dir_process):
            res_dir = convert(
                input_path=str(self.dir_path),
                target_format="PDF",
                output_path=str(out_sub_dir),
                overwrite=True,
                use_cache=False,
            )
            self.assertTrue(res_dir["success"])
            self.assertEqual(Path(res_dir.get("output_directory")).resolve(), out_sub_dir.resolve())

    def test_failure_and_skipped_branch_token_capping(self):
        src_dir = self.dir_path / "fail_batch"
        src_dir.mkdir()
        for i in range(30):
            (src_dir / f"f_{i:02d}.png").touch()

        def fake_failing_process(*args, **kwargs):
            failed_details = kwargs.get("failed_details")
            if failed_details is not None:
                for i in range(30):
                    failed_details.append({"file": f"f_{i:02d}.png", "error": "Simulated conversion failure"})
            return []

        with patch("convergent.Converter.prepare_conversion", return_value=True), \
             patch("convergent.Converter.process", side_effect=fake_failing_process):
            res_fail = convert(
                input_path=str(src_dir),
                target_format="PDF",
                output_path=str(src_dir),
                use_cache=False,
            )
            self.assertFalse(res_fail["success"])
            self.assertEqual(len(res_fail["failed_files"]), 10)
            self.assertTrue(res_fail.get("failed_truncated"))
            self.assertIn("failed_manifest_path", res_fail)
            manifest_file = Path(res_fail["failed_manifest_path"])
            self.assertTrue(manifest_file.exists())
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            self.assertEqual(len(data), 30)
            manifest_file.unlink(missing_ok=True)

        def fake_skipped_process(*args, **kwargs):
            skipped_list = kwargs.get("skipped_out_list")
            if skipped_list is not None:
                for i in range(30):
                    skipped_list.append(f"f_{i:02d}.png")
            return []

        with patch("convergent.Converter.prepare_conversion", return_value=True), \
             patch("convergent.Converter.process", side_effect=fake_skipped_process):
            res_skip = convert(
                input_path=str(src_dir),
                target_format="PDF",
                output_path=str(src_dir),
                overwrite=False,
                use_cache=False,
            )
            self.assertTrue(res_skip["success"])
            self.assertEqual(len(res_skip["skipped_files"]), 10)
            self.assertTrue(res_skip.get("skipped_truncated"))
            self.assertIn("skipped_manifest_path", res_skip)
            manifest_file = Path(res_skip["skipped_manifest_path"])
            self.assertTrue(manifest_file.exists())
            manifest_file.unlink(missing_ok=True)

    def test_pptx_to_html_warning_attachment(self):
        fake_pptx = self.dir_path / "presentation.pptx"
        fake_pptx.touch()

        def fake_pptx_process(*args, **kwargs):
            out_p = self.dir_path / "presentation.html"
            out_p.touch()
            return [str(out_p)]

        with patch("convergent.Converter.prepare_conversion", return_value=True), \
             patch("convergent.Converter.process", side_effect=fake_pptx_process):
            res = convert(
                input_path=str(fake_pptx),
                target_format="HTML",
                output_path=str(self.dir_path),
                use_cache=False,
            )
            self.assertTrue(res["success"])
            self.assertIn("warning", res)
            self.assertIn("PPTX to HTML conversion via LibreOffice may have limited visual fidelity", res["warning"])

    def test_mcp_output_alias_cannot_overwrite_original_input(self):
        src_png = self.dir_path / "original_source.png"
        src_png.write_bytes(b"original png bytes")
        alias_jpg = self.dir_path / "alias.jpg"
        try:
            os.symlink(str(src_png), str(alias_jpg))
        except OSError:
            self.skipTest("Symlinks not supported on this filesystem")

        res = convert(
            input_path=str(src_png),
            target_format="JPG",
            output_path=str(alias_jpg),
            overwrite=True,
            use_cache=False,
        )
        self.assertFalse(res["success"])
        self.assertIn("resolves to an original input file", res["error"])
        self.assertEqual(src_png.read_bytes(), b"original png bytes")


class TestMCPSpecializedTools(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_tools_reject_missing_files(self):
        cases = [
            ("pdf_to_images", lambda: pdf_to_images(pdf_path=str(self.dir_path / "ghost.pdf"))),
            ("extract_audio", lambda: extract_audio(video_path=str(self.dir_path / "ghost.mp4"))),
            ("ocr", lambda: ocr(input_path=str(self.dir_path / "ghost.png"))),
            ("stt", lambda: stt(input_path=str(self.dir_path / "ghost.wav"))),
        ]
        for tool_name, fn in cases:
            with self.subTest(tool=tool_name):
                res = fn()
                self.assertFalse(res["success"])
                self.assertIn("File not found", res["error"])

    def test_convenience_tools_accept_and_forward_overwrite(self):
        f = self.dir_path / "input.png"
        f.touch()

        with patch("mcp_server.server.convert", return_value={"success": True, "converted_files": []}) as mock_conv:
            ocr(input_path=str(f), overwrite=False)
            self.assertFalse(mock_conv.call_args[1]["overwrite"])

            stt(input_path=str(self.dir_path / "audio.mp3"), overwrite=False)
            self.assertFalse(mock_conv.call_args[1]["overwrite"])

            extract_audio(video_path=str(self.dir_path / "video.mp4"), overwrite=False)
            self.assertFalse(mock_conv.call_args[1]["overwrite"])

            pdf_to_images(pdf_path=str(self.dir_path / "doc.pdf"), overwrite=False)
            self.assertFalse(mock_conv.call_args[1]["overwrite"])

    def test_helper_boundary_guards_rejections(self):
        dir_res = pdf_to_images(str(self.dir_path))
        self.assertFalse(dir_res["success"])
        self.assertIn("expects a single PDF file, but received a directory", dir_res["error"])

        fake_txt = self.dir_path / "notes.txt"
        fake_txt.touch()
        txt_res = pdf_to_images(str(fake_txt))
        self.assertFalse(txt_res["success"])
        self.assertIn("expects a .pdf file", txt_res["error"])

        fake_md = self.dir_path / "doc.md"
        fake_md.touch()
        ocr_md_res = ocr(str(fake_md))
        self.assertFalse(ocr_md_res["success"])
        self.assertIn("use 'convert'", ocr_md_res["error"])

        fake_html = self.dir_path / "page.html"
        fake_html.touch()
        ocr_html_res = ocr(str(fake_html))
        self.assertFalse(ocr_html_res["success"])
        self.assertIn("use 'convert'", ocr_html_res["error"])

    def test_pdf_to_images_unsupported_format(self):
        doc = self.dir_path / "doc.pdf"
        doc.touch()
        res = pdf_to_images(pdf_path=str(doc), target_format="EXE")
        self.assertFalse(res["success"])
        self.assertIn("Unsupported target image format", res["error"])

    def test_pdf_to_images_natural_sorting_and_truncation(self):
        doc_pdf = self.dir_path / "doc.pdf"
        doc_pdf.touch()
        img_dir = self.dir_path / "doc_images"
        img_dir.mkdir()
        created_paths = []
        for idx in range(1, 61):
            p = img_dir / f"page_{idx}.jpg"
            p.touch()
            created_paths.append(str(p))

        with patch("mcp_server.server.convert") as mock_conv:
            mock_conv.return_value = {
                "success": True,
                "count": len(created_paths),
                "converted_files": [str(img_dir)],
                "target_format": "JPG",
            }
            res = pdf_to_images(pdf_path=str(doc_pdf))
            self.assertTrue(res["success"])
            self.assertEqual(res["count"], 60)
            self.assertTrue(res["truncated"])
            self.assertEqual(len(res["images"]), 10)
            self.assertTrue(res["images"][0].endswith("page_1.jpg"))
            self.assertTrue(res["images"][1].endswith("page_2.jpg"))
            self.assertTrue(res["images"][9].endswith("page_10.jpg"))

    def test_pdf_to_images_overwrite_false_and_file_output_path(self):
        doc_pdf = self.dir_path / "report.pdf"
        doc_pdf.write_bytes(b"%PDF-1.4\n")

        res_file_out = pdf_to_images(pdf_path=str(doc_pdf), output_path=str(self.dir_path / "page.jpg"))
        self.assertFalse(res_file_out["success"])
        self.assertIn("directory path", res_file_out["error"].lower())

        existing_default_dir = self.dir_path / "report_images"
        existing_default_dir.mkdir()
        res_dup_default = pdf_to_images(pdf_path=str(doc_pdf), overwrite=False)
        self.assertFalse(res_dup_default["success"])
        self.assertIn("Destination already exists", res_dup_default["error"])

        custom_out = self.dir_path / "custom_out"
        (custom_out / "report_images").mkdir(parents=True)
        res_dup_custom = pdf_to_images(pdf_path=str(doc_pdf), output_path=str(custom_out), overwrite=False)
        self.assertFalse(res_dup_custom["success"])
        self.assertIn("Destination already exists", res_dup_custom["error"])

    def test_pdf_to_images_format_isolation(self):
        dummy_pdf = self.dir_path / "corrupt.pdf"
        dummy_pdf.touch()
        out_images_dir = self.dir_path / "stale_out"
        out_images_dir.mkdir()
        (out_images_dir / "old_page.png").touch()

        with patch("mcp_server.server.convert", return_value={"success": True, "converted_files": [str(out_images_dir)]}):
            res = pdf_to_images(pdf_path=str(dummy_pdf), target_format="JPG", output_path=str(out_images_dir))
            self.assertFalse(res["success"])
            self.assertEqual(res["count"], 0)
            self.assertEqual(res["images"], [])

    def test_extract_audio_validation(self):
        dummy_video = self.dir_path / "video.mp4"
        dummy_video.touch()

        res_gif = extract_audio(video_path=str(dummy_video), target_format="GIF")
        self.assertFalse(res_gif["success"])
        self.assertIn("Invalid audio target format", res_gif["error"])

        with patch("mcp_server.server.convert", return_value={"success": True, "converted_files": ["video.aac"]}):
            res_aac = extract_audio(video_path=str(dummy_video), target_format="AAC")
            self.assertTrue(res_aac["success"])

        with patch("mcp_server.server.convert", return_value={"success": True, "converted_files": ["video.ogg"]}):
            res_ogg = extract_audio(str(dummy_video), target_format="OGG")
            self.assertTrue(res_ogg["success"])

    def test_finding_12_preview_truncation(self):
        ocr_out = self.dir_path / "ocr_output.txt"
        ocr_out.write_text("A" * 1200)

        with patch("mcp_server.server.convert") as mock_conv:
            mock_conv.return_value = {
                "success": True,
                "count": 1,
                "converted_files": [str(ocr_out)],
                "target_format": "TXT",
            }
            res = ocr(input_path=str(ocr_out), preview_length=200)
            self.assertEqual(res["total_characters"], 1200)
            self.assertIn("truncated, 1200 total characters", res["extracted_text_preview"])
            self.assertTrue(len(res["extracted_text_preview"]) < 300)

    def test_perform_ocr_docx_no_binary_preview(self):
        docx_file = self.dir_path / "output.docx"
        docx_file.write_bytes(b"PK\x03\x04\x14\x00fake_zip_binary")
        with patch("mcp_server.server.convert") as mock_conv:
            mock_conv.return_value = {
                "success": True,
                "count": 1,
                "converted_files": [str(docx_file)],
                "target_format": "DOCX",
            }
            res = ocr(input_path=str(docx_file), target_format="DOCX")
            self.assertIsNone(res.get("total_characters"))
            self.assertEqual(res.get("extracted_text_preview"), "[Text extracted and saved to DOCX document]")

    def test_perform_ocr_directory_aggregates_total_characters_and_labels_preview(self):
        img_dir = self.dir_path / "scans"
        img_dir.mkdir()
        f1 = self.dir_path / "page1.txt"
        f2 = self.dir_path / "page2.txt"
        f1.write_text("Hello")
        f2.write_text("World!")
        with patch("mcp_server.server.convert", return_value={
            "success": True,
            "count": 2,
            "converted_files": [str(f1), str(f2)],
            "target_format": "TXT",
        }):
            res = ocr(input_path=str(img_dir), preview_length=500)
        self.assertTrue(res["success"])
        self.assertEqual(res["total_characters"], 11)
        self.assertIn("page1.txt", res["extracted_text_preview"])
        self.assertIn("page2.txt", res["extracted_text_preview"])

    def test_perform_ocr_pdf_summary_metadata(self):
        pdf_out = self.dir_path / "searchable.pdf"
        pdf_out.write_bytes(b"%PDF-1.4\n")
        with patch("mcp_server.server.convert") as mock_conv:
            mock_conv.return_value = {
                "success": True,
                "count": 1,
                "converted_files": [str(pdf_out)],
                "target_format": "PDF",
            }
            res = ocr(input_path=str(pdf_out), target_format="PDF")
        self.assertTrue(res["success"])
        self.assertIsNone(res.get("total_characters"))
        self.assertEqual(
            res.get("extracted_text_preview"),
            "[Searchable OCR text layer embedded in PDF document]",
        )

    def test_mcp_perform_ocr_failure_does_not_preview(self):
        sample = self.dir_path / "sample.jpg"
        sample.touch()

        with patch("mcp_server.server.convert", return_value={"success": False, "error": "OCR engine failed"}):
            res = ocr(input_path=str(sample))
            self.assertFalse(res["success"])
            self.assertIsNone(res.get("extracted_text_preview"))

    def test_encrypted_pdf_ocr_mcp_rejected_without_zero_byte_output(self):
        from customs.run_command import LAST_COMMAND_STDERR, LAST_COMMAND_STDOUT

        enc_pdf = self.dir_path / "encrypted.pdf"
        enc_pdf.write_bytes(b"%PDF-1.4\n1 0 obj << /Encrypt 2 0 R >> endobj\n%%EOF\n")

        def fake_gs_encrypted(cmd, *args, **kwargs):
            if cmd[0] == "gs":
                LAST_COMMAND_STDERR.set("   **** This file requires a password for access.")
                LAST_COMMAND_STDOUT.set("   **** Error: Couldn't initialise file.")
                return True, ""
            if cmd[0] == "sips":
                raise AssertionError("sips fallback must not run after gs fails on encrypted PDF")
            return False, "unexpected"

        def fake_which(c):
            if c in ("gs", "sips", "tesseract", "pandoc"):
                return f"/usr/bin/{c}"
            return None

        try:
            with patch("modules.ocr.shutil.which", side_effect=fake_which), \
                 patch("modules.ocr.run_command", side_effect=fake_gs_encrypted):
                out_txt_custom = self.dir_path / "custom_out.txt"
                res_ocr = ocr(input_path=str(enc_pdf), target_format="TXT", output_path=str(out_txt_custom))
                self.assertFalse(res_ocr["success"])
                self.assertIn("encrypted or password-protected PDF", res_ocr["error"])
                self.assertFalse((self.dir_path / "encrypted.txt").exists())
                self.assertFalse(out_txt_custom.exists())

                res_conv = convert(input_path=str(enc_pdf), target_format="TXT", use_cache=False)
                self.assertFalse(res_conv["success"])
                self.assertIn("encrypted or password-protected PDF", res_conv["error"])
                self.assertFalse((self.dir_path / "encrypted.txt").exists())

                out_pdf_custom = self.dir_path / "ocr_out.pdf"
                res_pdf = ocr(input_path=str(enc_pdf), target_format="PDF", output_path=str(out_pdf_custom))
                self.assertFalse(res_pdf["success"])
                self.assertIn("encrypted or password-protected PDF", res_pdf["error"])
                self.assertFalse(out_pdf_custom.exists())
        finally:
            LAST_COMMAND_STDERR.set("")
            LAST_COMMAND_STDOUT.set("")

    def test_stt_model_aliases_fallback_and_validation(self):
        dummy_audio = self.dir_path / "audio.mp3"
        dummy_audio.touch()

        with patch(
            "mcp_server.server.convert",
            side_effect=lambda *a, **k: {"success": True, "converted_files": []},
        ) as mock_cc:
            res_unknown = stt(input_path=str(dummy_audio), model="custom-gpt-whisper-unknown")
            self.assertEqual(res_unknown.get("model_used"), "base")
            self.assertIn("warning", res_unknown)
            self.assertIn("Falling back to 'base'", res_unknown["warning"])

            res_turbo = stt(input_path=str(dummy_audio), model="large-v3-turbo")
            self.assertEqual(res_turbo.get("model_used"), "turbo")
            self.assertEqual(res_turbo.get("model_requested"), "large-v3-turbo")
            self.assertNotIn("warning", res_turbo)

            res_large_v3 = stt(input_path=str(dummy_audio), model="large-v3")
            self.assertEqual(res_large_v3.get("model_used"), "turbo")
            self.assertEqual(res_large_v3.get("model_requested"), "large-v3")

            res_medium = stt(input_path=str(dummy_audio), model="medium")
            self.assertEqual(res_medium.get("model_used"), "small")
            self.assertEqual(res_medium.get("model_requested"), "medium")

            res_std = stt(input_path=str(dummy_audio), model="standard")
            self.assertTrue(res_std["success"])
            self.assertEqual(res_std["model_used"], "base")
            self.assertEqual(res_std["model_requested"], "standard")
            self.assertEqual(mock_cc.call_args[1]["model"], "base")

        dummy_opus = self.dir_path / "test.opus"
        dummy_opus.touch()
        res_opus = stt(input_path=str(dummy_opus))
        self.assertFalse(res_opus.get("success"))
        self.assertIn("Invalid input format '.opus'", res_opus.get("error"))

    def test_perform_stt_mcp_missing_model_message(self):
        dummy_audio = self.dir_path / "audio.mp3"
        dummy_audio.touch()
        raw_err = "Whisper model 'small' (~466 MB) is not installed. Rerun conversion with --install-deps to download it."
        with patch("mcp_server.server.convert", return_value={"success": False, "error": raw_err, "converted_files": []}):
            res = stt(input_path=str(dummy_audio), model="small")
        self.assertFalse(res["success"])
        self.assertNotIn("Rerun conversion with --install-deps", res["error"])
        self.assertIn("python convergent.py --install-deps", res["error"])

    def test_specialized_tools_input_and_target_validation(self):
        vid_file = self.dir_path / "recording.mp4"
        vid_file.touch()
        img_file = self.dir_path / "photo.png"
        img_file.touch()

        res_ocr = ocr(input_path=str(vid_file))
        self.assertFalse(res_ocr["success"])
        self.assertIn("stt", res_ocr["error"])

        res_ocr_target = ocr(input_path=str(img_file), target_format="PNG")
        self.assertFalse(res_ocr_target["success"])
        self.assertIn("Supported OCR text targets", res_ocr_target["error"])

        res_stt = stt(input_path=str(img_file))
        self.assertFalse(res_stt["success"])
        self.assertIn("ocr", res_stt["error"])

        res_stt_target = stt(input_path=str(vid_file), target_format="DOCX")
        self.assertFalse(res_stt_target["success"])
        self.assertIn("Supported transcript/subtitle targets", res_stt_target["error"])

    def test_combine_files_empty_and_unsupported(self):
        res = combine(file_paths=[])
        self.assertFalse(res["success"])
        self.assertIn("No valid existing files", res["error"])

        unsupported_file = self.dir_path / "data.xyz"
        unsupported_file.write_bytes(b"xyz")
        res2 = combine(file_paths=[str(unsupported_file)])
        self.assertFalse(res2["success"])
        self.assertIn("Unsupported file type", res2["error"])

    def test_finding_7_combine_files_rejects_mixed_formats(self):
        p1 = self.dir_path / "document.pdf"
        p2 = self.dir_path / "video.mp4"
        p1.write_bytes(b"%PDF")
        p2.write_bytes(b"MP4")

        res = combine(file_paths=[str(p1), str(p2)])
        self.assertFalse(res["success"])
        self.assertIn("mismatched file types", res["error"])

    def test_combine_files_rejects_non_pdf_output_for_pdf_docx_pptx(self):
        d1 = self.dir_path / "a.docx"
        d2 = self.dir_path / "b.docx"
        d1.write_bytes(b"docx1")
        d2.write_bytes(b"docx2")
        res_docx = combine(file_paths=[str(d1), str(d2)], output_path=str(self.dir_path / "merged.docx"))
        self.assertFalse(res_docx["success"])
        self.assertIn(".pdf", res_docx["error"])

        p1 = self.dir_path / "a.pptx"
        p2 = self.dir_path / "b.pptx"
        p1.write_bytes(b"pptx1")
        p2.write_bytes(b"pptx2")
        res_pptx = combine(file_paths=[str(p1), str(p2)], output_path=str(self.dir_path / "merged.pptx"))
        self.assertFalse(res_pptx["success"])
        self.assertIn(".pdf", res_pptx["error"])

        pdf1 = self.dir_path / "a.pdf"
        pdf2 = self.dir_path / "b.pdf"
        pdf1.write_bytes(b"%PDF-1.4\n")
        pdf2.write_bytes(b"%PDF-1.4\n")
        res_noext = combine(file_paths=[str(pdf1), str(pdf2)], output_path=str(self.dir_path / "merged"))
        self.assertFalse(res_noext["success"])
        self.assertIn(".pdf", res_noext["error"])

    def test_combine_files_single_file_warning(self):
        single_pdf = self.dir_path / "only_one.pdf"
        single_pdf.write_bytes(b"%PDF-1.4\n")
        out_pdf = self.dir_path / "combined.pdf"
        with patch("mcp_server.server.conv.combine_pdfs", return_value=out_pdf):
            res = combine(file_paths=[str(single_pdf)], output_path=str(out_pdf))
        self.assertTrue(res["success"])
        self.assertEqual(res["output_file"], str(out_pdf))
        self.assertEqual(
            res.get("warnings"),
            ["Only 1 input file was provided; created output without merging multiple files."],
        )

        second_pdf = self.dir_path / "second.pdf"
        second_pdf.write_bytes(b"%PDF-1.4\n")
        with patch("mcp_server.server.conv.combine_pdfs", return_value=out_pdf):
            res_multi = combine(file_paths=[str(single_pdf), str(second_pdf)], output_path=str(out_pdf))
        self.assertTrue(res_multi["success"])
        self.assertNotIn("warnings", res_multi)

    def test_combine_rejects_input_as_output_mcp(self):
        pdf1 = self.dir_path / "a.pdf"
        pdf2 = self.dir_path / "b.pdf"
        pdf1.write_bytes(b"%PDF-1.4 a")
        pdf2.write_bytes(b"%PDF-1.4 b")

        mcp_res = combine([str(pdf1), str(pdf2)], output_path=str(pdf1))
        self.assertFalse(mcp_res["success"])
        self.assertIn("cannot be one of input files", mcp_res["error"])

    def test_combine_files_allows_existing_directory_target(self):
        p1 = self.dir_path / "doc1.pdf"
        p2 = self.dir_path / "doc2.pdf"
        p1.touch()
        p2.touch()

        out_dir = self.dir_path / "my_output_dir"
        out_dir.mkdir()

        with patch("mcp_server.server.conv.combine_pdfs", return_value=out_dir / "combined.pdf"):
            res = combine(file_paths=[str(p1), str(p2)], output_path=str(out_dir), overwrite=False)
            self.assertTrue(res.get("success"), msg=res.get("error"))
            self.assertEqual(res.get("output_file"), str(out_dir / "combined.pdf"))

    def test_split_file_missing_and_unsupported(self):
        res = split(file_path=str(self.dir_path / "ghost.pdf"))
        self.assertFalse(res["success"])
        self.assertIn("File not found", res["error"])

        unsupported_file = self.dir_path / "data.xyz"
        unsupported_file.write_bytes(b"xyz")
        res2 = split(file_path=str(unsupported_file))
        self.assertFalse(res2["success"])
        self.assertIn("Unsupported file type", res2["error"])

    def test_split_file_auto_mode_and_truncation(self):
        dummy_video = self.dir_path / "clip.mp4"
        dummy_video.touch()
        with patch("mcp_server.server.conv.split_video", return_value=str(self.dir_path / "split_out")) as mock_split_vid:
            (self.dir_path / "split_out").mkdir(exist_ok=True)
            split(file_path=str(dummy_video))
            self.assertEqual(mock_split_vid.call_args[1]["mode"], "interval")

        dummy_pdf = self.dir_path / "doc.pdf"
        dummy_pdf.touch()
        with patch("mcp_server.server.conv.split_pdf", return_value=str(self.dir_path / "split_out")) as mock_split_pdf:
            split(file_path=str(dummy_pdf))
            self.assertEqual(mock_split_pdf.call_args[1]["mode"], "pages")

    def test_split_file_cleans_stale_parts_on_resplit_preserves_other_files(self):
        from modules.split import record_split_generated_file

        dummy_pdf = self.dir_path / "doc.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4\n")
        out_dir = self.dir_path / "split_out"
        out_dir.mkdir()
        stale1 = out_dir / "part_1_1-2.pdf"
        stale2 = out_dir / "part_2_3-4.pdf"
        canary = out_dir / "canary.txt"
        stale1.write_bytes(b"old1")
        stale2.write_bytes(b"old2")
        canary.write_text("keep")

        def fake_split_pdf(*args, **kwargs):
            new_part = out_dir / "part_1_1-3.pdf"
            new_part.write_bytes(b"new1")
            record_split_generated_file(new_part)
            return out_dir

        with patch("mcp_server.server.conv.split_pdf", side_effect=fake_split_pdf), \
             patch("modules.split.send_to_trash") as mock_trash:
            res = split(file_path=str(dummy_pdf), mode="parts", num_parts=1, output_dir=str(out_dir))
        self.assertTrue(res["success"])
        self.assertEqual(res["count"], 1)
        self.assertEqual([Path(p).name for p in res["split_files"]], ["part_1_1-3.pdf"])
        self.assertFalse(stale1.exists())
        self.assertFalse(stale2.exists())
        self.assertTrue(canary.exists())
        mock_trash.assert_not_called()

    def test_split_file_rejects_incompatible_modes_and_warns_ignored_args(self):
        vid = self.dir_path / "clip.mp4"
        vid.write_bytes(b"mp4")
        mp3 = self.dir_path / "song.mp3"
        mp3.write_bytes(b"mp3")
        pdf = self.dir_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        gif = self.dir_path / "anim.gif"
        gif.write_bytes(b"GIF89a")

        for media_f in (vid, mp3):
            for bad_mode in ("pages", "frames"):
                res = split(file_path=str(media_f), mode=bad_mode)
                self.assertFalse(res["success"])
                self.assertIn("not supported", res["error"])
                self.assertIn("interval", res["error"])

        for bad_doc_mode in ("interval", "frames"):
            res = split(file_path=str(pdf), mode=bad_doc_mode)
            self.assertFalse(res["success"])
            self.assertIn("not supported", res["error"])
            self.assertIn("pages", res["error"])

        res_gif = split(file_path=str(gif), mode="pages")
        self.assertFalse(res_gif["success"])
        self.assertIn("not supported", res_gif["error"])
        self.assertIn("frames", res_gif["error"])

        out_dir = self.dir_path / "pdf_pages_out"
        out_dir.mkdir()
        with patch("mcp_server.server.conv.split_pdf") as mock_split_pdf:
            def fake_pages(*args, **kwargs):
                (out_dir / "page_001.pdf").write_bytes(b"p1")
                return str(out_dir)

            mock_split_pdf.side_effect = fake_pages
            res_warn = split(file_path=str(pdf), mode="pages", num_parts=2, output_dir=str(out_dir))
            self.assertTrue(res_warn["success"])
            self.assertTrue(any("ignores" in w for w in res_warn.get("warnings", [])))

    def test_mcp_split_file_returns_only_new_files(self):
        split_dir = self.dir_path / "split_output"
        split_dir.mkdir()
        (split_dir / "old_sibling.txt").write_text("old")

        doc = self.dir_path / "book.pdf"
        doc.touch()

        def fake_split_pdf(*args, **kwargs):
            (split_dir / "page_1.pdf").write_text("page 1")
            return str(split_dir)

        with patch("mcp_server.server.conv.split_pdf", side_effect=fake_split_pdf):
            res = split(file_path=str(doc), output_dir=str(split_dir))
            self.assertTrue(res["success"])
            self.assertEqual(res["count"], 1)
            self.assertEqual(len(res["split_files"]), 1)
            self.assertTrue(res["split_files"][0].endswith("page_1.pdf"))

    def test_split_file_pdf_ranges_warning_and_rejection(self):
        pdf_file = self.dir_path / "doc.pdf"
        pdf_file.touch()

        with patch("modules.split.get_pdf_page_count", return_value=3):
            res_all_bad = split(str(pdf_file), ranges="bad,9-12")
            self.assertFalse(res_all_bad["success"])
            self.assertIn("No valid ranges provided", res_all_bad["error"])

        out_split = self.dir_path / "split_res"
        out_split.mkdir()
        (out_split / "part_1_1-1.pdf").touch()

        with patch("modules.split.get_pdf_page_count", return_value=3), \
             patch("mcp_server.server.conv.split_pdf", return_value=out_split):
            res_partial = split(str(pdf_file), ranges="1-1,bad,9-12", output_dir=str(out_split))
            self.assertTrue(res_partial["success"])
            self.assertIn("warnings", res_partial)
            self.assertEqual(len(res_partial["warnings"]), 2)

    def test_split_file_reports_partial_success(self):
        from convergent import Converter
        from modules import split as split_mod

        sample_vid = self.dir_path / "split_partial.mp4"
        sample_vid.touch()

        def fake_split(p, **kwargs):
            out_d = self.dir_path / "partial_out"
            out_d.mkdir(parents=True, exist_ok=True)
            (out_d / "part_001.mp4").touch()
            split_mod.record_split_failed_parts([{"part": 2, "error": "Destination was a directory"}])
            return out_d

        with patch.object(Converter, "split_video", side_effect=fake_split):
            res = split(str(sample_vid), mode="parts", num_parts=2)
            self.assertTrue(res["success"])
            self.assertTrue(res.get("partial_success", False))
            self.assertEqual(len(res.get("failed_parts", [])), 1)
            self.assertEqual(res["failed_parts"][0]["part"], 2)
            self.assertIn("warnings", res)

    def test_split_diagnostics_isolation(self):
        from convergent import Converter
        from modules import split as split_mod

        split_mod.record_split_failed_parts([{"part": 2, "error": "Disk full"}])
        self.assertEqual(len(split_mod.get_split_failed_parts()), 1)

        pdf_f = self.dir_path / "valid.pdf"
        pdf_f.touch()
        out_split = self.dir_path / "pdf_split_out"
        out_split.mkdir()
        (out_split / "part_1.pdf").touch()

        with patch("modules.split.get_pdf_page_count", return_value=1), \
             patch.object(Converter, "split_pdf", return_value=out_split):
            res = split(str(pdf_f), mode="pages")
            self.assertTrue(res["success"])
            self.assertFalse(res.get("partial_success", False))
            self.assertNotIn("failed_parts", res)

    def test_audio_and_gif_split_failure_tracking(self):
        wav_file = self.dir_path / "audio.wav"
        wav_file.touch()

        call_count = [0]
        audio_cmds = []

        def fake_audio_run_cmd(cmd, **kwargs):
            call_count[0] += 1
            audio_cmds.append(cmd)
            return False, "Target blocked by directory"

        with patch("convergent.ensure_dependencies", return_value=True), \
             patch("modules.split.get_media_duration", return_value=60.0), \
             patch("modules.split.run_command", side_effect=fake_audio_run_cmd):
            res = split(str(wav_file), mode="parts", num_parts=2)
            self.assertFalse(res["success"])
            self.assertEqual(call_count[0], 1)
            self.assertEqual(audio_cmds[0][audio_cmds[0].index("-f") + 1], "segment")
            self.assertEqual(len(res.get("failed_parts", [])), 1)
            self.assertEqual(res["failed_parts"][0]["part"], 1)
            self.assertIn("Target blocked by directory", res["failed_parts"][0]["error"])
            self.assertIn("Target blocked by directory", res["error"])

        gif_file = self.dir_path / "anim.gif"
        gif_file.touch()
        call_count[0] = 0

        def fake_gif_run_cmd(cmd, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                Path(cmd[-1]).touch()
                return True, ""
            return False, "Output write permission denied"

        with patch("convergent.ensure_dependencies", return_value=True), \
             patch("modules.split.get_media_duration", return_value=10.0), \
             patch("modules.split.run_command", side_effect=fake_gif_run_cmd):
            res = split(str(gif_file), mode="parts", num_parts=2)
            self.assertTrue(res["success"])
            self.assertTrue(res.get("partial_success", False))
            self.assertEqual(len(res.get("failed_parts", [])), 1)
            self.assertEqual(res["failed_parts"][0]["part"], 2)
            self.assertIn("Output write permission denied", res["failed_parts"][0]["error"])

    def test_mcp_split_file_generates_manifest_and_detailed_errors(self):
        from modules.split import record_split_failed_parts

        pdf_file = self.dir_path / "big_doc.pdf"
        pdf_file.touch()

        fake_split_dir = self.dir_path / "split_many"
        fake_split_dir.mkdir()
        for i in range(55):
            (fake_split_dir / f"page_{i:03d}.pdf").touch()

        with patch("mcp_server.server.conv.split_pdf", return_value=fake_split_dir):
            res = split(str(pdf_file), output_dir=str(fake_split_dir))
            self.assertTrue(res["success"])
            self.assertEqual(res["count"], 55)
            self.assertTrue(res["truncated"])
            self.assertEqual(len(res["split_files"]), 10)
            self.assertIn("manifest_path", res)
            self.assertTrue(Path(res["manifest_path"]).exists())

        def fake_split_fail(*args, **kwargs):
            record_split_failed_parts([{"part": 1, "error": "Ghostscript memory error"}])
            return None

        with patch("mcp_server.server.conv.split_pdf", side_effect=fake_split_fail):
            fail_res = split(str(pdf_file))
            self.assertFalse(fail_res["success"])
            self.assertIn("Ghostscript memory error", fail_res["error"])
            self.assertIn("failed_parts", fail_res)

    def test_finding_8_compress_and_decompress_tools(self):
        test_file = self.dir_path / "hello.txt"
        test_file.write_text("Hello MCP Archive")

        comp_res = compress(
            file_paths=[str(test_file)],
            output_name="test_archive.zip",
            output_dir=str(self.dir_path),
        )
        self.assertTrue(comp_res["success"])
        self.assertTrue(Path(comp_res["archive_path"]).exists())

        extract_dir = self.dir_path / "extracted_contents"
        decomp_res = decompress(
            archive_path=comp_res["archive_path"],
            output_dir=str(extract_dir),
        )
        self.assertTrue(decomp_res["success"])
        self.assertTrue((extract_dir / "hello.txt").exists())
        self.assertEqual((extract_dir / "hello.txt").read_text(), "Hello MCP Archive")

    def test_compress_files_respects_overwrite(self):
        src = self.dir_path / "note.txt"
        src.write_text("compress me", encoding="utf-8")
        archive_path = self.dir_path / "bundle.zip"
        archive_path.write_bytes(b"existing_archive")

        res_no = compress(
            file_paths=[str(src)],
            output_name="bundle.zip",
            output_dir=str(self.dir_path),
            overwrite=False,
        )
        self.assertFalse(res_no["success"])
        self.assertIn("Destination already exists", res_no["error"])
        self.assertEqual(archive_path.read_bytes(), b"existing_archive")

        res_yes = compress(
            file_paths=[str(src)],
            output_name="bundle.zip",
            output_dir=str(self.dir_path),
            overwrite=True,
        )
        self.assertTrue(res_yes["success"], msg=res_yes.get("error"))
        self.assertTrue(zipfile.is_zipfile(archive_path))

    def test_decompress_archive_respects_overwrite(self):
        zip_path = self.dir_path / "bundle.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("file1.txt", "new_from_zip")
            zf.writestr("sub/file2.txt", "nested_from_zip")

        out_dir = self.dir_path / "out"
        out_dir.mkdir()
        unrelated = out_dir / "unrelated.txt"
        unrelated.write_text("keep_me", encoding="utf-8")

        res_non_colliding = decompress(str(zip_path), output_dir=str(out_dir), overwrite=False)
        self.assertTrue(res_non_colliding["success"], msg=res_non_colliding.get("error"))
        self.assertEqual((out_dir / "file1.txt").read_text(encoding="utf-8"), "new_from_zip")
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep_me")

        (out_dir / "file1.txt").write_text("original_local", encoding="utf-8")
        res_collide = decompress(str(zip_path), output_dir=str(out_dir), overwrite=False)
        self.assertFalse(res_collide["success"])
        self.assertIn("conflicting file", res_collide["error"])
        self.assertEqual((out_dir / "file1.txt").read_text(encoding="utf-8"), "original_local")
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep_me")

        res_overwrite = decompress(str(zip_path), output_dir=str(out_dir), overwrite=True)
        self.assertTrue(res_overwrite["success"], msg=res_overwrite.get("error"))
        self.assertEqual((out_dir / "file1.txt").read_text(encoding="utf-8"), "new_from_zip")

        tgz_path = self.dir_path / "pkg.tar.gz"
        payload = self.dir_path / "item.txt"
        payload.write_text("from_tar", encoding="utf-8")
        with tarfile.open(tgz_path, "w:gz") as tf:
            tf.add(payload, arcname="item.txt")

        default_dir = self.dir_path / "pkg"
        default_dir.mkdir()
        (default_dir / "keep.txt").write_text("do_not_trash", encoding="utf-8")
        res_tgz_ok = decompress(str(tgz_path), overwrite=False)
        self.assertTrue(res_tgz_ok["success"], msg=res_tgz_ok.get("error"))
        self.assertEqual((default_dir / "keep.txt").read_text(encoding="utf-8"), "do_not_trash")
        self.assertEqual((default_dir / "item.txt").read_text(encoding="utf-8"), "from_tar")

        (default_dir / "item.txt").write_text("local_edit", encoding="utf-8")
        res_tgz_collide = decompress(str(tgz_path), overwrite=False)
        self.assertFalse(res_tgz_collide["success"])
        self.assertEqual((default_dir / "item.txt").read_text(encoding="utf-8"), "local_edit")
        self.assertEqual((default_dir / "keep.txt").read_text(encoding="utf-8"), "do_not_trash")

    def test_decompress_archive_compound_suffixes_mcp(self):
        tar_gz = self.dir_path / "bundle.tar.gz"
        tar_gz.write_bytes(b"fake")
        expected_dir = self.dir_path / "bundle"

        def fake_decompress(path, output_dir=None, interactive=False, password=None):
            expected_dir.mkdir(exist_ok=True)
            (expected_dir / "file.txt").write_text("hi")
            return True, "", expected_dir

        with patch("mcp_server.server.conv.decompress", side_effect=fake_decompress):
            res = decompress(archive_path=str(tar_gz))
        self.assertTrue(res["success"])
        self.assertEqual(Path(res["output_dir"]).name, "bundle")
        self.assertEqual(res["extracted_files_count"], 1)

    def test_compress_rejects_input_as_output(self):
        f1 = self.dir_path / "file1.zip"
        f1.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

        res = compress(file_paths=[str(f1)], output_name="file1.zip", output_dir=str(self.dir_path))
        self.assertFalse(res["success"])
        self.assertIn("cannot be one of input files", res["error"])

    def test_compress_rejects_password_on_tar(self):
        f1 = self.dir_path / "file1.txt"
        f1.write_text("content")

        res = compress(
            file_paths=[str(f1)],
            output_name="archive.tar.gz",
            format="TAR.GZ",
            output_dir=str(self.dir_path),
            password="secretpassword",
        )
        self.assertFalse(res["success"])
        self.assertIn("TAR archives do not support password encryption", res["error"])

    def test_decompress_archive_accurate_member_count(self):
        zip_path = self.dir_path / "archive.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("file1.txt", "hello")
            zf.writestr("file2.txt", "world")

        out_dir = self.dir_path / "extracted"
        out_dir.mkdir()
        (out_dir / "unrelated.txt").write_text("other")

        res1 = decompress(str(zip_path), output_dir=str(out_dir))
        self.assertTrue(res1["success"])
        self.assertEqual(res1["extracted_files_count"], 2)

        res2 = decompress(str(zip_path), output_dir=str(out_dir))
        self.assertTrue(res2["success"])
        self.assertEqual(res2["extracted_files_count"], 2)

    def test_tar_decompress_excludes_appledouble(self):
        zip_path = self.dir_path / "sample.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("real.txt", "real content")
            zf.writestr("__MACOSX/._real.txt", "apple double metadata")
            zf.writestr("._real2.txt", "apple double metadata")

        res = decompress(str(zip_path), output_dir=str(self.dir_path / "zip_out"))
        self.assertTrue(res["success"])
        self.assertEqual(res["extracted_files_count"], 1)

    def test_finding_9_resize_media_tool(self):
        img_file = self.dir_path / "sample.png"
        img_file.write_bytes(b"dummy")

        with patch("modules.resize.resize_single_file", return_value=("sample.png", True, "", 0.05)):
            res = resize(
                file_path=str(img_file),
                scale_percent=50,
                output_path=str(self.dir_path / "scaled.png"),
            )
            self.assertTrue(res["success"])
            self.assertIn("scaled.png", res["output_file"])
            self.assertIn("duration_seconds", res)

    def test_resize_media_width_only(self):
        with patch("modules.resize.resize_single_file", return_value=("test.jpg", True, "", 0.05)) as mock_resize:
            dummy_img = self.dir_path / "img.jpg"
            dummy_img.touch()
            res = resize(file_path=str(dummy_img), width=300)
            self.assertTrue(res["success"])
            self.assertEqual(mock_resize.call_args[1]["method"], "w")
            self.assertEqual(mock_resize.call_args[1]["scale_val"], 300)

    def test_resize_media_validation_and_extensions(self):
        img = self.dir_path / "photo.jpg"
        img.write_bytes(b"jpg")
        pdf = self.dir_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        txt = self.dir_path / "note.txt"
        txt.write_text("hello", encoding="utf-8")
        svg = self.dir_path / "icon.svg"
        svg.write_text("<svg/>", encoding="utf-8")
        mp3 = self.dir_path / "audio.mp3"
        mp3.write_bytes(b"mp3")

        res_ar5 = resize(file_path=str(img), width=100, aspect_ratio="5")
        self.assertFalse(res_ar5["success"])
        self.assertIn("aspect ratio", res_ar5["error"].lower())

        for bad_fps in (0, -24, True, "30"):
            vid = self.dir_path / "clip.mp4"
            vid.write_bytes(b"mp4")
            res_fps = resize(file_path=str(vid), fps=bad_fps)
            self.assertFalse(res_fps["success"], f"Expected failure for fps={bad_fps!r}")
            self.assertIn("fps", res_fps["error"].lower())

        for non_vid in (img, pdf):
            res_nonvid_fps = resize(file_path=str(non_vid), width=100, fps=30)
            self.assertFalse(res_nonvid_fps["success"])
            self.assertIn("video", res_nonvid_fps["error"].lower())

        res_noop = resize(file_path=str(img))
        self.assertFalse(res_noop["success"])
        self.assertIn("no operation", res_noop["error"].lower())

        for bad_file in (txt, svg, mp3):
            res_unsup = resize(file_path=str(bad_file), width=100)
            self.assertFalse(res_unsup["success"])
            self.assertIn("unsupported file format", res_unsup["error"].lower())

        for ext in (".avi", ".mkv", ".webm"):
            v = self.dir_path / f"sample{ext}"
            v.write_bytes(b"video")
            with patch("modules.resize.resize_single_file", return_value=(v.name, True, "", 0.05)):
                res_v = resize(file_path=str(v), fps=24)
                self.assertTrue(res_v["success"], f"Expected success for {ext}: {res_v}")

        vid_cap = self.dir_path / "cap_test.mp4"
        vid_cap.write_bytes(b"video")
        with patch("modules.resize.resize_single_file", return_value=(vid_cap.name, True, "", 0.05)) as mock_cap:
            res_cap = resize(file_path=str(vid_cap), fps=30)
            self.assertTrue(res_cap["success"])
            self.assertEqual(mock_cap.call_args[1]["fps"], 30)
            self.assertTrue(mock_cap.call_args[1]["keep_lower_fps"])

            res_exact = resize(file_path=str(vid_cap), fps=30, keep_lower_fps=False)
            self.assertTrue(res_exact["success"])
            self.assertFalse(mock_cap.call_args[1]["keep_lower_fps"])

    def test_resize_media_rejects_conflicting_scale_percent_and_dimensions(self):
        img = self.dir_path / "photo.png"
        img.write_bytes(b"png")

        for kwargs in (
            {"width": 100, "scale_percent": 50},
            {"height": 100, "scale_percent": 50},
            {"width": 100, "height": 200, "scale_percent": 50},
            {"resolution": "720p", "width": 100},
            {"resolution": "720p", "height": 100},
            {"resolution": "720p", "scale_percent": 50},
        ):
            res = resize(file_path=str(img), **kwargs)
            self.assertFalse(res["success"])
            self.assertIn("Conflicting sizing parameters", res["error"])

    def test_resize_media_resolution_parameter(self):
        vid = self.dir_path / "clip.mp4"
        vid.write_bytes(b"mp4")

        with patch("modules.resize.resize_single_file", return_value=("clip.mp4", True, "", 0.05)) as mock_resize:
            res_720 = resize(file_path=str(vid), resolution="720p")
            self.assertTrue(res_720["success"])
            self.assertEqual(mock_resize.call_args[1]["method"], "r")
            self.assertEqual(mock_resize.call_args[1]["scale_val"], 720)
            self.assertTrue(mock_resize.call_args[1]["keep_lower_resolution"])

            res_4k = resize(file_path=str(vid), resolution="4K", keep_lower_resolution=False)
            self.assertTrue(res_4k["success"])
            self.assertEqual(mock_resize.call_args[1]["method"], "r")
            self.assertEqual(mock_resize.call_args[1]["scale_val"], 2160)
            self.assertFalse(mock_resize.call_args[1]["keep_lower_resolution"])

            res_int = resize(file_path=str(vid), resolution=144)
            self.assertTrue(res_int["success"])
            self.assertEqual(mock_resize.call_args[1]["method"], "r")
            self.assertEqual(mock_resize.call_args[1]["scale_val"], 144)

            res_height = resize(file_path=str(vid), height=400)
            self.assertTrue(res_height["success"])
            self.assertEqual(mock_resize.call_args[1]["method"], "2")
            self.assertEqual(mock_resize.call_args[1]["scale_val"], 400)

        for bad_res in ("0p", "-720", "invalid", True, ""):
            res_bad = resize(file_path=str(vid), resolution=bad_res)
            self.assertFalse(res_bad["success"], f"Expected failure for resolution={bad_res!r}")
            self.assertIn("resolution", res_bad["error"].lower())

    def test_strict_parameter_bounds_and_mode_validation(self):
        src = self.dir_path / "media.mp4"
        src.touch()

        res_w0 = resize(str(src), width=0)
        self.assertFalse(res_w0["success"])
        self.assertIn("Invalid width", res_w0["error"])

        res_h0 = resize(str(src), height=-5)
        self.assertFalse(res_h0["success"])
        self.assertIn("Invalid height", res_h0["error"])

        res_scale0 = resize(str(src), scale_percent=0)
        self.assertFalse(res_scale0["success"])
        self.assertIn("Invalid scale_percent", res_scale0["error"])

        res_aspect = resize(str(src), aspect_ratio="bad_aspect")
        self.assertFalse(res_aspect["success"])
        self.assertIn("Unsupported aspect ratio", res_aspect["error"])

        res_parts0 = split(str(src), num_parts=0)
        self.assertFalse(res_parts0["success"])
        self.assertIn("Invalid num_parts", res_parts0["error"])

        res_inv0 = split(str(src), interval=0)
        self.assertFalse(res_inv0["success"])
        self.assertIn("Invalid interval", res_inv0["error"])

        res_mode = split(str(src), mode="invalid_mode")
        self.assertFalse(res_mode["success"])
        self.assertIn("Invalid mode", res_mode["error"])

    def test_mcp_combine_and_resize_support_overwrite(self):
        f1 = self.dir_path / "part1.txt"
        f2 = self.dir_path / "part2.txt"
        f1.write_text("p1")
        f2.write_text("p2")
        out_txt = self.dir_path / "merged.txt"
        out_txt.write_text("existing merged")

        res_combine = combine([str(f1), str(f2)], output_path=str(out_txt), overwrite=False)
        self.assertFalse(res_combine["success"])
        self.assertIn("Destination already exists", res_combine["error"])

        img = self.dir_path / "photo.png"
        img.write_bytes(b"\x89PNG")
        out_resized = self.dir_path / "photo_resized.png"
        out_resized.write_bytes(b"existing resized")

        res_resize = resize(str(img), width=100, output_path=str(out_resized), overwrite=False)
        self.assertFalse(res_resize["success"])
        self.assertIn("Destination already exists", res_resize["error"])

    def test_resize_media_surfaces_missing_magick_and_ffprobe(self):
        dummy_img = self.dir_path / "test.png"
        dummy_img.touch()

        with patch("shutil.which", return_value=None):
            res_img = resize(file_path=str(dummy_img), width=200)
            self.assertFalse(res_img.get("success"))
            self.assertIn("ImageMagick ('magick') is not installed", res_img.get("error"))

            dummy_video = self.dir_path / "test.mp4"
            dummy_video.touch()
            res_vid = resize(file_path=str(dummy_video), width=200)
            self.assertFalse(res_vid.get("success"))
            self.assertIn("FFmpeg ('ffprobe') is not installed", res_vid.get("error"))

            dummy_mov = self.dir_path / "test.mov"
            dummy_mov.touch()
            res_mov = resize(file_path=str(dummy_mov), width=200)
            self.assertFalse(res_mov.get("success"))
            self.assertIn("FFmpeg ('ffprobe') is not installed", res_mov.get("error"))

    def test_mcp_resize_pdf(self):
        if not shutil.which("gs"):
            self.skipTest("Ghostscript required")
        from modules import resize as resize_mod

        pdf_path = self.dir_path / "mcp_test.pdf"
        subprocess.run(
            [
                "gs", "-sDEVICE=pdfwrite", "-dDEVICEWIDTHPOINTS=600", "-dDEVICEHEIGHTPOINTS=800",
                f"-sOutputFile={pdf_path}", "-dBATCH", "-dNOPAUSE", "-c", "showpage",
            ],
            check=True,
            capture_output=True,
        )

        res = resize(file_path=str(pdf_path), scale_percent=50.0)
        self.assertTrue(res["success"], f"MCP resize failed: {res.get('error')}")
        self.assertTrue(Path(res["output_file"]).exists())
        w, h = resize_mod.get_pdf_dimensions(Path(res["output_file"]))
        self.assertEqual((w, h), (300, 400))


class TestMCPConcurrency(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_mcp_concurrency_non_blocking(self):
        async def check_concurrency():
            task_slow = asyncio.create_task(
                mcp._tool_manager.get_tool("convert").run({
                    "input_path": str(self.dir_path / "nonexistent.jpg"),
                    "target_format": "PNG",
                })
            )
            task_fast = asyncio.create_task(
                mcp._tool_manager.get_tool("list_supported_formats").run({})
            )
            res_fast = await task_fast
            res_slow = await task_slow
            self.assertIn("format_mapping", res_fast)
            self.assertFalse(res_slow["success"])

        asyncio.run(check_concurrency())


class TestMCPAsyncSession(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_client_session_stdio(self):
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[str(PROJECT_ROOT / "mcp_server" / "server.py")],
            env=None,
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                init_res = await asyncio.wait_for(session.initialize(), timeout=5.0)
                self.assertEqual(init_res.serverInfo.name, "Convergent")
                self.assertIn("isError=true", init_res.instructions or "")

                tools_res = await asyncio.wait_for(session.list_tools(), timeout=5.0)
                tool_names = [t.name for t in tools_res.tools]
                for expected_tool in (
                    "convert",
                    "list_supported_formats",
                    "pdf_to_images",
                    "ocr",
                    "stt",
                    "compress",
                    "decompress",
                    "resize",
                ):
                    self.assertIn(expected_tool, tool_names)
                for t in tools_res.tools:
                    self.assertIsNone(t.outputSchema, f"{t.name} should not emit outputSchema")
                    self.assertNotIn("title", t.inputSchema, f"{t.name} should strip title from inputSchema")

                call_res = await asyncio.wait_for(session.call_tool("list_supported_formats", {}), timeout=5.0)
                self.assertFalse(call_res.isError)
                self.assertIsNone(call_res.structuredContent)
                self.assertNotIn("\n  ", call_res.content[0].text)


if __name__ == "__main__":
    unittest.main()
