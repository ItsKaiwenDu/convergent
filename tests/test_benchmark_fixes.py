"""Regression unit tests for P0 and P1 bugs found in the real-world benchmark."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import convergent
from customs import cache, file_process
from customs.run_command import CURRENT_CHILD_THREADS
from mcp_server import server as mcp_server
from modules import combine, compress, decompress, image, macos_image, ocr, pdf_engine, resize, split, video


class TestBenchmarkFixes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_combine_pdfs_does_not_fallback_to_gs_on_encrypted_pdf(self):
        p1 = self.dir / "a.pdf"
        p2 = self.dir / "enc.pdf"
        p1.write_bytes(b"%PDF-1.4\n")
        p2.write_bytes(b"%PDF-1.4\n")
        out = self.dir / "merged.pdf"

        with patch("modules.combine.merge_pdfs_fast", return_value=(False, "Encrypted PDF: enc.pdf")), \
             patch("modules.combine.run_command") as mock_gs:
            res = combine.combine_pdfs([str(p1), str(p2)], output_path=str(out), interactive=False)

        self.assertIsNone(res)
        mock_gs.assert_not_called()
        self.assertIn("encrypted pdf", combine.LAST_COMBINE_ERROR.lower())

    def test_combine_pdfs_rejects_gs_password_warning_with_rc0(self):
        p1 = self.dir / "a.pdf"
        p2 = self.dir / "enc.pdf"
        p1.write_bytes(b"%PDF-1.4\n")
        p2.write_bytes(b"%PDF-1.4\n")
        out = self.dir / "merged.pdf"

        def fake_gs(cmd):
            for arg in cmd:
                if arg.startswith("-sOUTPUTFILE="):
                    Path(arg.split("=", 1)[1]).write_bytes(b"%PDF-1.4\npartial\n")
            return True, ""

        with patch("modules.combine.merge_pdfs_fast", return_value=(False, "parser failed")), \
             patch("modules.combine.run_command", side_effect=fake_gs), \
             patch("modules.combine.get_last_command_stderr", return_value="**** This file requires a password for access."), \
             patch("modules.combine.get_last_command_stdout", return_value=""):
            res = combine.combine_pdfs([str(p1), str(p2)], output_path=str(out), interactive=False)

        self.assertIsNone(res)
        self.assertFalse(out.exists())
        self.assertIn("encrypted", combine.LAST_COMBINE_ERROR.lower())

    def test_combine_pdfs_rejects_gs_short_page_count(self):
        p1 = self.dir / "a.pdf"
        p2 = self.dir / "b.pdf"
        p1.write_bytes(b"%PDF-1.4\n")
        p2.write_bytes(b"%PDF-1.4\n")
        out = self.dir / "merged.pdf"

        def fake_gs(cmd):
            for arg in cmd:
                if arg.startswith("-sOUTPUTFILE="):
                    Path(arg.split("=", 1)[1]).write_bytes(b"%PDF-1.4\nshort\n")
            return True, ""

        def fake_count(path, allow_subprocess=True):
            return 3 if Path(path).name in ("a.pdf", "b.pdf") else 3

        with patch("modules.combine.merge_pdfs_fast", return_value=(False, "parser failed")), \
             patch("modules.combine.run_command", side_effect=fake_gs), \
             patch("modules.combine.get_last_command_stderr", return_value=""), \
             patch("modules.combine.get_last_command_stdout", return_value=""), \
             patch("modules.combine.get_pdf_page_count_fast", side_effect=fake_count):
            res = combine.combine_pdfs([str(p1), str(p2)], output_path=str(out), interactive=False)

        self.assertIsNone(res)
        self.assertFalse(out.exists())
        self.assertIn("3 of 6", combine.LAST_COMBINE_ERROR)

    def test_split_pdf_accepts_num_parts_alias(self):
        pdf = self.dir / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        out_dir = self.dir / "out"

        def fake_fast_ranges(src, specs):
            results = []
            for idx, _s, _e, out_file in specs:
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(b"%PDF-1.4\n")
                results.append((idx, out_file, True, ""))
            return True, results

        with patch("modules.split.get_pdf_page_count", return_value=10), \
             patch("modules.split.split_pdf_ranges_fast", side_effect=fake_fast_ranges):
            res = split.split_pdf(str(pdf), mode="num_parts", num_parts=4, output_dir=str(out_dir), interactive=False)

        self.assertEqual(res, out_dir)
        self.assertEqual(len(list(out_dir.glob("*.pdf"))), 4)

    def test_split_video_accurate_places_t_after_i_and_handles_subtitles(self):
        mkv = self.dir / "clip.mkv"
        mkv.write_bytes(b"fake")
        out_dir = self.dir / "out_mkv"
        cmds = []

        def fake_run(cmd):
            cmds.append(cmd)
            Path(cmd[-1]).write_bytes(b"part")
            return True, ""

        with patch("modules.split.get_media_duration", return_value=40.0), \
             patch("modules.split.get_video_encoder", return_value=("libx264", ["-pix_fmt", "yuv420p"], "sw")), \
             patch("modules.split.get_hwaccel_cmd_parts", return_value=([], [], ["-pix_fmt", "yuv420p"])), \
             patch("modules.split.run_command", side_effect=fake_run):
            split.split_video(str(mkv), mode="ranges", ranges="0-10,15-30", accurate=True, output_dir=str(out_dir), interactive=False)

        self.assertEqual(len(cmds), 2)
        for cmd, expected_t in zip(cmds, ("10.0", "15.0")):
            i_idx = cmd.index("-i")
            t_idx = cmd.index("-t")
            self.assertGreater(t_idx, i_idx)
            self.assertEqual(cmd[t_idx + 1], expected_t)
            self.assertNotIn("-to", cmd)
            self.assertIn("-map", cmd)
            self.assertIn("0:s?", cmd)
            self.assertIn("-c:s", cmd)

    def test_ocr_pdf_uses_plain_pandoc_and_guards_inplace_overwrite(self):
        pdf = self.dir / "digital.pdf"
        pdf.write_bytes(b"%PDF-1.4\noriginal\n")

        with patch("modules.ocr._extract_pdf_text_per_page", return_value=["Heading #1 <tag> $42.00"]):
            ok, err = ocr.convert_image_to_text(pdf, "PDF")
        self.assertFalse(ok)
        self.assertIn("in-place", err.lower())
        self.assertEqual(pdf.read_bytes(), b"%PDF-1.4\noriginal\n")

        calls = []

        def fake_subproc(cmd, capture_output=True, text=True):
            calls.append(cmd)
            if "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).write_bytes(b"%PDF-1.4\nrendered\n")
            else:
                Path(cmd[-1]).write_bytes(b"%PDF-1.4\nrendered\n")
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("modules.ocr._extract_pdf_text_per_page", return_value=["Heading #1 <tag> $42.00"]), \
             patch("modules.ocr.which_cached", side_effect=lambda name, fn=None: "/usr/bin/pandoc" if name == "pandoc" else None), \
             patch("modules.ocr.subprocess.run", side_effect=fake_subproc):
            ok2, err2 = ocr.convert_image_to_text(pdf, "PDF", allow_overwrite_source=True)
        self.assertTrue(ok2, err2)
        self.assertEqual(calls[0][:3], ["pandoc", "-f", "plain"])
        self.assertIn("--pdf-engine=typst", calls[0])

    def test_ocr_pdf_typst_fallback_quotes_raw_text(self):
        img = self.dir / "symbols.png"
        img.write_bytes(b"png")
        typ_contents = []

        def fake_subproc(cmd, capture_output=True, text=True):
            typ_contents.append(Path(cmd[2]).read_text(encoding="utf-8"))
            Path(cmd[3]).write_bytes(b"%PDF-1.4\nok\n")
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("modules.ocr.HAS_MACOS_VISION", False), \
             patch("modules.ocr._ocr_tesseract", return_value='# Title\n$43.00 <lazy> "quoted" \\slash'), \
             patch("modules.ocr.which_cached", side_effect=lambda name, fn=None: "/usr/bin/typst" if name == "typst" else None), \
             patch("modules.ocr.subprocess.run", side_effect=fake_subproc):
            ok, err = ocr.convert_image_to_text(img, "PDF")
        self.assertTrue(ok, err)
        self.assertEqual(len(typ_contents), 1)
        self.assertIn('\\"', typ_contents[0])
        self.assertIn("\\\\slash", typ_contents[0])
        self.assertIn("<lazy>", typ_contents[0])

    def test_animated_gif_to_gif_bypasses_sips_and_uses_magick(self):
        gif = self.dir / "anim.gif"
        gif.write_bytes(b"GIF89a")
        cmds = []

        def fake_run(cmd):
            cmds.append(cmd)
            Path(cmd[-1]).write_bytes(b"GIF89a_out")
            return True, ""

        with patch("modules.image._is_animated_gif", return_value=True), \
             patch("modules.image.which_cached", side_effect=lambda name, fn=None: f"/usr/bin/{name}" if name in ("magick", "sips") else None), \
             patch("modules.image.run_command", side_effect=fake_run):
            ok, err = image.convert_image(gif, "GIF")

        self.assertTrue(ok, err)
        self.assertEqual(len(cmds), 1)
        self.assertEqual(cmds[0][0], "magick")
        self.assertEqual(cmds[0][1], str(gif))
        self.assertNotIn("[0]", cmds[0][1])

    def test_pdf_engine_copy_protected_uses_decrypt_return_value(self):
        pdf = self.dir / "owner_locked.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")

        fake_reader = MagicMock()
        fake_reader.is_encrypted = True  # Mimics pypdf 6.16.1 leaving is_encrypted=True after decrypt("")
        fake_reader.decrypt.return_value = 1  # PasswordType.USER_PASSWORD
        fake_reader.pages = [object(), object()]

        fake_pypdf = MagicMock()
        fake_pypdf.PdfReader.return_value = fake_reader

        with patch("modules.pdf_engine._get_fitz", return_value=None), \
             patch("modules.pdf_engine._get_pikepdf", return_value=None), \
             patch("modules.pdf_engine._get_pypdf", return_value=fake_pypdf):
            n = pdf_engine.get_pdf_page_count_fast(pdf, allow_subprocess=False)

        self.assertEqual(n, 2)
        fake_reader.decrypt.assert_called_once_with("")

    def test_cache_v0_legacy_migration_without_last_accessed_column(self):
        db = self.dir / "legacy_v0.sqlite"
        conn = sqlite3.connect(str(db))
        conn.execute(
            """CREATE TABLE entries (
                key TEXT PRIMARY KEY,
                src_path TEXT,
                src_hash TEXT,
                src_mtime REAL,
                src_size INTEGER,
                out_path TEXT,
                out_mtime REAL,
                params_hash TEXT,
                created_at REAL
            )"""
        )
        conn.execute(
            "INSERT INTO entries VALUES ('k1', '/a', 'h1', 1.0, 10, '/b', 2.0, 'p1', 100.0)"
        )
        conn.execute("PRAGMA user_version = 0;")
        conn.commit()
        conn.close()

        mgr = cache.CacheManager(db_path=db)
        try:
            ver = mgr.conn.execute("PRAGMA user_version;").fetchone()[0]
            cols = {r[1] for r in mgr.conn.execute("PRAGMA table_info(entries);").fetchall()}
            idxs = {r[1] for r in mgr.conn.execute("PRAGMA index_list(entries);").fetchall()}
            self.assertEqual(ver, 2)
            self.assertIn("last_accessed_at", cols)
            self.assertIn("src_mtime_ns", cols)
            self.assertIn("idx_last_accessed", idxs)
        finally:
            mgr.close()

    def test_decompress_passes_child_thread_cap_flag(self):
        arch = self.dir / "sample.tar.xz"
        arch.write_bytes(b"fake")
        captured = []

        def fake_run(cmd, cwd=None, env=None):
            captured.append(cmd)
            return True, ""

        token = CURRENT_CHILD_THREADS.set(3)
        try:
            with patch("modules.decompress.which_cached", side_effect=lambda name, fn=None: f"/usr/bin/{name}" if name in ("tar", "xz") else None), \
                 patch("modules.decompress.run_command", side_effect=fake_run):
                ok, _, _ = decompress.decompress(str(arch), output_dir=str(self.dir / "out"))
        finally:
            CURRENT_CHILD_THREADS.reset(token)

        self.assertTrue(ok)
        self.assertIn("--use-compress-program=xz -d -T3", captured[0])

    def test_video_vt_fallback_preserves_audio_copy_before_aac_retry(self):
        src = self.dir / "movie.mkv"
        src.write_bytes(b"fake")
        cmds = []

        def fake_run(cmd):
            cmds.append(cmd)
            if "h264_videotoolbox" in cmd:
                return False, "vt error -12908"
            return True, ""

        with patch("modules.video._probe_stream_codecs", return_value=({"msmpeg4v2"}, {"mp3"})), \
             patch("modules.video.get_video_encoder", return_value=("h264_videotoolbox", ["-q:v", "65"], "vt")), \
             patch("modules.video.get_hwaccel_cmd_parts", return_value=([], [], ["-q:v", "65"])), \
             patch("modules.video.run_command", side_effect=fake_run):
            ok, err = video.convert_video(src, "MP4")

        self.assertTrue(ok, err)
        self.assertEqual(len(cmds), 2)
        self.assertEqual(cmds[1][cmds[1].index("-c:a") + 1], "copy")
        self.assertIn("0:a?", cmds[1])

    def test_resize_video_mkv_maps_audio_and_subtitles(self):
        src = self.dir / "multi.mkv"
        src.write_bytes(b"fake")
        cmds = []

        def fake_run(cmd):
            cmds.append(cmd)
            Path(cmd[-1]).write_bytes(b"resized")
            return True, ""

        with patch("modules.resize._probe_video_stream", return_value=(1024, 576, 24.0)), \
             patch("modules.resize.get_video_encoder", return_value=("libx264", ["-pix_fmt", "yuv420p"], "sw")), \
             patch("modules.resize.get_hwaccel_cmd_parts", return_value=([], [], ["-pix_fmt", "yuv420p"])), \
             patch("modules.resize.run_command", side_effect=fake_run):
            _, ok, err, _ = resize.resize_single_file(src, "2", 480, None, keep_lower_resolution=True)

        self.assertTrue(ok, err)
        self.assertIn("0:a?", cmds[0])
        self.assertIn("0:s?", cmds[0])
        self.assertIn("-c:s", cmds[0])

    def test_tif_ocr_and_tar_zst_parity(self):
        tif_def = next(fd for fd in file_process.FORMAT_REGISTRY if fd.name == "TIF")
        for fmt in ("TXT", "MD", "DOCX"):
            self.assertIn(fmt, tif_def.targets)

        self.assertEqual(mcp_server._normalize_compress_format("tzst"), "TAR.ZST")
        self.assertEqual(mcp_server._normalize_compress_format(".tar.zst"), "TAR.ZST")

    def test_cli_jobs_validation_rejects_zero_and_negative(self):
        for bad in ("0", "-2"):
            proc = subprocess.run(
                [sys.executable, str(Path(convergent.__file__).resolve()), "--jobs", bad],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertIn("--jobs", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
