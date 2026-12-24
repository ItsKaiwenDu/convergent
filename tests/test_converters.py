import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from convergent import Converter
from customs import hwaccel
from customs.file_process import FORMAT_REGISTRY
from customs.run_command import LAST_COMMAND_STDERR, LAST_COMMAND_STDOUT
from modules import audio as audio_mod
from modules import doc, image, ocr, pdf_manip
from modules import stt as stt_mod
from modules import video as video_mod


class TestImageAndOCR(unittest.TestCase):
    def setUp(self):
        self.conv = Converter()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_webp_in_format_registry_and_conv_targets(self):
        self.assertIn("TXT", self.conv.formats["WEBP"])
        self.assertIn("MD", self.conv.formats["WEBP"])
        self.assertIn("DOCX", self.conv.formats["WEBP"])

        webp_def = next(fd for fd in FORMAT_REGISTRY if fd.name == "WEBP")
        self.assertIn("TXT", webp_def.targets)
        self.assertIn("MD", webp_def.targets)
        self.assertIn("DOCX", webp_def.targets)

    @patch("modules.ocr.HAS_MACOS_VISION", False)
    @patch("modules.ocr._ocr_tesseract", return_value="Recognized text from webp")
    @patch("modules.ocr._convert_image_to_temp_png")
    def test_convert_webp_to_text(self, mock_convert_png, mock_ocr):
        webp_file = self.dir_path / "sample.webp"
        webp_file.write_bytes(b"dummy webp content")

        success, err = ocr.convert_image_to_text(webp_file, "TXT")
        self.assertTrue(success)
        self.assertEqual(err, "")
        mock_convert_png.assert_not_called()
        mock_ocr.assert_called_once_with(webp_file)

        output_txt = self.dir_path / "sample.txt"
        self.assertTrue(output_txt.exists())
        self.assertEqual(output_txt.read_text(encoding="utf-8"), "Recognized text from webp")

    @patch("modules.ocr.HAS_MACOS_VISION", False)
    @patch("modules.ocr._convert_image_to_temp_png")
    def test_convert_webp_to_text_tesseract_fallback_to_temp_png(self, mock_convert_png):
        webp_file = self.dir_path / "fallback.webp"
        webp_file.write_bytes(b"dummy webp content")

        fake_png = self.dir_path / "fake_tmp.png"
        fake_png.write_bytes(b"dummy png content")
        mock_convert_png.return_value = fake_png

        def fake_tesseract(path_arg):
            if path_arg == webp_file:
                raise RuntimeError("unsupported webp decode")
            return "Recognized via fallback png"

        with patch("modules.ocr._ocr_tesseract", side_effect=fake_tesseract) as mock_ocr:
            success, err = ocr.convert_image_to_text(webp_file, "TXT")

        self.assertTrue(success)
        self.assertEqual(err, "")
        mock_convert_png.assert_called_once_with(webp_file)
        self.assertEqual(mock_ocr.call_count, 2)
        self.assertFalse(fake_png.exists())
        self.assertEqual(self.dir_path.joinpath("fallback.txt").read_text(encoding="utf-8"), "Recognized via fallback png")

    def test_convert_heic_ocr_vision_skips_temp_png_and_tesseract_uses_temp_png(self):
        heic_file = self.dir_path / "photo.heic"
        heic_file.write_bytes(b"fake heic")

        with patch("modules.ocr.HAS_MACOS_VISION", True), \
             patch("modules.ocr._ocr_macos_native", return_value="Vision HEIC text") as mock_vision, \
             patch("modules.ocr._convert_image_to_temp_png") as mock_convert_png, \
             patch("modules.ocr._ocr_tesseract") as mock_tess:
            ok, err = ocr.convert_image_to_text(heic_file, "TXT")
        self.assertTrue(ok, err)
        mock_vision.assert_called_once_with(heic_file)
        mock_convert_png.assert_not_called()
        mock_tess.assert_not_called()

        fake_png = self.dir_path / "heic_tmp.png"
        fake_png.write_bytes(b"png")
        with patch("modules.ocr.HAS_MACOS_VISION", False), \
             patch("modules.ocr._convert_image_to_temp_png", return_value=fake_png) as mock_convert_png, \
             patch("modules.ocr._ocr_tesseract", return_value="Tesseract HEIC text") as mock_tess:
            ok, err = ocr.convert_image_to_text(heic_file, "TXT")
        self.assertTrue(ok, err)
        mock_convert_png.assert_called_once_with(heic_file)
        mock_tess.assert_called_once_with(fake_png)
        self.assertFalse(fake_png.exists())

    @patch("modules.ocr.convert_image_to_text", return_value=(True, ""))
    def test_converter_convert_image_delegates_to_ocr(self, mock_ocr_convert):
        webp_file = self.dir_path / "sample.webp"
        webp_file.write_bytes(b"dummy")

        self.conv.convert_image(webp_file, "TXT")
        mock_ocr_convert.assert_called_once_with(webp_file, "TXT")

    @patch("shutil.which")
    @patch("subprocess.run")
    def test_convert_image_to_temp_png_sips(self, mock_run, mock_which):
        mock_which.side_effect = lambda cmd: "/usr/bin/sips" if cmd == "sips" else None
        mock_run.return_value = MagicMock(returncode=0)

        webp_file = self.dir_path / "test.webp"
        webp_file.touch()

        with patch.object(Path, "exists", return_value=True):
            tmp_path = ocr._convert_image_to_temp_png(webp_file)
            self.assertTrue(str(tmp_path).endswith("_ocr_tmp.png"))
            mock_run.assert_called_once()
            args = mock_run.call_args[0][0]
            self.assertEqual(args[0], "sips")
            self.assertIn("png", args)

    def test_image_strip_metadata_auto_orient(self):
        src_img = self.dir_path / "rotated.jpg"
        src_img.write_bytes(b"\xFF\xD8\xFF\xE0\x00\x10JFIF")

        def fake_strip_cmd(cmd, cwd=None):
            if cmd[0] in ("sips", "magick", "convert"):
                Path(cmd[-1]).write_bytes(b"fake-image-bytes")
            return True, ""

        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.macos_image.is_available", return_value=False), \
             patch("modules.image.shutil.which", side_effect=lambda c: f"/usr/local/bin/{c}" if c in ("sips", "magick") else None), \
             patch("modules.image.run_command", side_effect=fake_strip_cmd) as mock_cmd:
            success, _ = image.convert_image(src_img, "JPG", strip_metadata=True)
            self.assertTrue(success)
            self.assertEqual(mock_cmd.call_count, 1)
            strip_call_args = mock_cmd.call_args_list[0][0][0]
            self.assertEqual(strip_call_args[0], "magick")
            self.assertIn("-auto-orient", strip_call_args)
            self.assertIn("+profile", strip_call_args)
            self.assertIn("!icc,*", strip_call_args)
            self.assertNotIn("-strip", strip_call_args)
            self.assertLess(strip_call_args.index("-auto-orient"), strip_call_args.index("+profile"))

    def test_heic_registry_routes_metadata_and_orientation_options(self):
        src_heic = self.dir_path / "photo.heic"
        src_heic.write_bytes(b"fake heic")

        def fake_run(cmd, cwd=None):
            Path(cmd[-1]).write_bytes(b"out-bytes")
            return True, ""

        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.macos_image.is_available", return_value=False), \
             patch("modules.image.shutil.which", side_effect=lambda c: f"/usr/local/bin/{c}" if c in ("sips", "magick") else None), \
             patch("modules.image.run_command", side_effect=fake_run) as mock_cmd:
            _, ok, err, _ = self.conv.process_single_file(src_heic, "JPG", strip_metadata=True)
            self.assertTrue(ok, err)
            self.assertEqual(mock_cmd.call_count, 1)
            magick_args = mock_cmd.call_args[0][0]
            self.assertEqual(magick_args[0], "magick")
            self.assertEqual(magick_args[1], f"{src_heic}[0]")
            self.assertIn("+profile", magick_args)
            self.assertIn("!icc,*", magick_args)

        mock_proc = MagicMock(stdout="  orientation: 6\n")
        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.macos_image.is_available", return_value=False), \
             patch("modules.image.shutil.which", side_effect=lambda c: "/usr/bin/sips" if c == "sips" else None), \
             patch("modules.image.subprocess.run", return_value=mock_proc), \
             patch("modules.image.run_command", side_effect=fake_run) as mock_cmd:
            _, ok, err, _ = self.conv.process_single_file(src_heic, "PNG", strip_metadata=False)
            self.assertTrue(ok, err)
            self.assertEqual(mock_cmd.call_count, 1)
            self.assertEqual(mock_cmd.call_args[0][0][0], "sips")
            self.assertIn("-r", mock_cmd.call_args[0][0])
            self.assertIn("90", mock_cmd.call_args[0][0])

    def test_image_sips_failure_falls_back_to_imagemagick(self):
        img_file = self.dir_path / "test_sips.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n")

        executed_cmds = []

        def fake_run_cmd(cmd, cwd=None):
            executed_cmds.append(cmd[0])
            if cmd[0] == "sips":
                return False, "sips permission error"
            if cmd[0] in ("magick", "convert"):
                Path(cmd[-1]).write_bytes(b"fake-image-bytes")
                return True, ""
            return False, "unknown"

        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.shutil.which", side_effect=lambda x: f"/usr/local/bin/{x}"), \
             patch("modules.image.run_command", side_effect=fake_run_cmd):
            success, _ = image.convert_image(img_file, "JPG")
            self.assertTrue(success)
            self.assertIn("sips", executed_cmds)
            self.assertIn("magick", executed_cmds)

    def test_sips_zero_byte_skipped_output_reports_failure(self):
        empty_jpg = self.dir_path / "empty.jpg"
        empty_jpg.write_bytes(b"")

        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.shutil.which", side_effect=lambda cmd: "/usr/bin/sips" if cmd == "sips" else None), \
             patch("modules.image.run_command", return_value=(True, "")):
            ok, err = image.convert_image(empty_jpg, "PNG")
            self.assertFalse(ok)
            self.assertTrue(len(err) > 0)

            empty_heic = self.dir_path / "empty.heic"
            empty_heic.write_bytes(b"")
            ok_heic, err_heic = image.convert_image(empty_heic, "JPG")
            self.assertFalse(ok_heic)
            self.assertTrue(len(err_heic) > 0)

    def test_convert_image_exif_auto_orient_with_sips(self):
        src_jpg = self.dir_path / "rotated.jpg"
        src_jpg.write_bytes(b"fake jpg")
        expected_png = self.dir_path / "rotated.png"

        cmds_sips = []

        def fake_run_sips(cmd):
            cmds_sips.append(cmd)
            expected_png.write_bytes(b"png")
            return True, ""

        mock_proc = MagicMock()
        mock_proc.stdout = "  orientation: 6\n"
        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.shutil.which", side_effect=lambda c: "/usr/bin/sips" if c == "sips" else None), \
             patch("modules.image.subprocess.run", return_value=mock_proc), \
             patch("modules.image.run_command", side_effect=fake_run_sips):
            ok, err = image.convert_image(src_jpg, "PNG", strip_metadata=False)
            self.assertTrue(ok, err)
            self.assertEqual(cmds_sips[0][0], "sips")
            self.assertIn("-r", cmds_sips[0])
            self.assertIn("90", cmds_sips[0])
            self.assertIn("orientation", cmds_sips[0])

    def test_svg_font_error_hint(self):
        svg = self.dir_path / "diagram.svg"
        svg.write_text("<svg><text>Hi</text></svg>")
        with patch("modules.image.shutil.which", side_effect=lambda c: "/usr/bin/magick" if c == "magick" else None), \
             patch("modules.image.run_command", return_value=(False, "magick: unable to read font `Helvetica'")):
            ok, err = image.convert_image(svg, "PNG")
        self.assertFalse(ok)
        self.assertIn("Freetype font missing for SVG <text>", err)

    def test_svg_missing_size_retries_with_inferred_size(self):
        svg = self.dir_path / "nosize.svg"
        svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" height="800"></svg>', encoding="utf-8")
        out_png = self.dir_path / "nosize.png"
        calls = []

        def fake_run(cmd, cwd=None):
            calls.append(cmd)
            if "-size" not in cmd:
                return False, "magick: must specify image size `tmp.svg' @ error/mvg.c/ReadMVGImage/187."
            out_png.write_bytes(b"png")
            return True, ""

        with patch("modules.image.shutil.which", side_effect=lambda c: "/usr/bin/magick" if c == "magick" else None), \
             patch("modules.image.run_command", side_effect=fake_run):
            ok, err = image.convert_image(svg, "PNG")
        self.assertTrue(ok, err)
        self.assertEqual(len(calls), 2)
        self.assertIn("-size", calls[1])
        self.assertIn("800x800", calls[1])

    def test_raw_to_heic_uses_sips_temp_png_bridge(self):
        raw_dng = self.dir_path / "sample.dng"
        raw_dng.write_bytes(b"fake-dng")
        out_heic = self.dir_path / "sample.heic"
        cmds = []

        def fake_run(cmd, cwd=None):
            cmds.append(cmd)
            Path(cmd[-1]).write_bytes(b"fake-bytes")
            return True, ""

        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c in ("sips", "magick") else None), \
             patch("modules.image.run_command", side_effect=fake_run):
            ok, err = image.convert_image(raw_dng, "HEIC", strip_metadata=False)
        self.assertTrue(ok, err)
        self.assertEqual(cmds[0][0], "sips")
        self.assertEqual(cmds[1][0], "magick")
        self.assertEqual(Path(cmds[1][-1]), out_heic)

    def test_exif_orientation_prefers_magick_auto_orient_when_available(self):
        src_jpg = self.dir_path / "rotated.jpg"
        src_jpg.write_bytes(b"fake jpg")
        expected_png = self.dir_path / "rotated.png"
        cmds = []

        def fake_run(cmd, cwd=None):
            cmds.append(cmd)
            expected_png.write_bytes(b"png")
            return True, ""

        mock_proc = MagicMock(stdout="  orientation: 6\n")
        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.macos_image.is_available", return_value=False), \
             patch("modules.image.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c in ("sips", "magick") else None), \
             patch("modules.image.subprocess.run", return_value=mock_proc), \
             patch("modules.image.run_command", side_effect=fake_run):
            ok, err = image.convert_image(src_jpg, "PNG", strip_metadata=False)
        self.assertTrue(ok, err)
        self.assertEqual(cmds[0][0], "magick")
        self.assertIn("-auto-orient", cmds[0])
        self.assertNotIn("-strip", cmds[0])

    def test_magick_input_arg_primary_frame_selection(self):
        self.assertEqual(image._magick_input_arg(Path("/tmp/a.HEIC"), "JPG"), "/tmp/a.HEIC[0]")
        self.assertEqual(image._magick_input_arg(Path("/tmp/a.HEIC"), "WEBP"), "/tmp/a.HEIC[0]")
        self.assertEqual(image._magick_input_arg(Path("/tmp/a.DNG"), "TIF"), "/tmp/a.DNG[0]")
        self.assertEqual(image._magick_input_arg(Path("/tmp/anim.gif"), "WEBP"), "/tmp/anim.gif")
        self.assertEqual(image._magick_input_arg(Path("/tmp/pages.tif"), "PDF"), "/tmp/pages.tif")

    def test_raw_orientation_does_not_bypass_sips_into_magick(self):
        raw_dng = self.dir_path / "portrait.dng"
        raw_dng.write_bytes(b"fake-dng")
        out_jpg = self.dir_path / "portrait.jpg"
        cmds = []

        def fake_run(cmd, cwd=None):
            cmds.append(cmd)
            out_jpg.write_bytes(b"jpg-bytes")
            return True, ""

        mock_proc = MagicMock(stdout="  orientation: 8\n")
        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.macos_image.is_available", return_value=False), \
             patch("modules.image.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c in ("sips", "magick") else None), \
             patch("modules.image.subprocess.run", return_value=mock_proc), \
             patch("modules.image.run_command", side_effect=fake_run):
            ok, err = image.convert_image(raw_dng, "JPG", strip_metadata=False)
        self.assertTrue(ok, err)
        self.assertEqual(cmds[0][0], "sips")

    def test_coreimage_preserves_display_p3_alpha_and_orientation_macos(self):
        if sys.platform != "darwin" or not image.macos_image.is_available():
            self.skipTest("macOS CoreImage bridge not available")
        if not shutil.which("magick") or not shutil.which("sips"):
            self.skipTest("magick/sips required to synthesize test fixtures")

        # 1. Display P3 image -> JPG with strip_metadata=True preserves Display P3 profile
        p3_src = self.dir_path / "p3_sample.png"
        p3_icc = Path("/System/Library/ColorSync/Profiles/Display P3.icc")
        if not p3_icc.exists():
            self.skipTest("Display P3 ICC profile not found on host")
        subprocess.run(
            ["magick", "-size", "32x24", "xc:rgb(200,40,40)", "-profile", str(p3_icc), str(p3_src)],
            check=True,
        )
        ok, err = image.convert_image(p3_src, "JPG", strip_metadata=True)
        self.assertTrue(ok, err)
        p3_out = self.dir_path / "p3_sample.jpg"
        self.assertTrue(p3_out.exists())
        sips_info = subprocess.run(["sips", "-g", "profile", str(p3_out)], capture_output=True, text=True, check=True).stdout
        self.assertIn("Display P3", sips_info)

        # 2. Transparent RGBA PNG -> JPG flattens alpha over white (not black)
        alpha_src = self.dir_path / "alpha.png"
        subprocess.run(
            ["magick", "-size", "16x16", "xc:none", str(alpha_src)],
            check=True,
        )
        ok, err = image.convert_image(alpha_src, "JPG", strip_metadata=False)
        self.assertTrue(ok, err)
        alpha_out = self.dir_path / "alpha.jpg"
        px = subprocess.run(
            ["magick", str(alpha_out), "-format", "%[fx:int(255*u.r)],%[fx:int(255*u.g)],%[fx:int(255*u.b)]", "info:"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        self.assertEqual(px, "255,255,255")

        # 3. Portrait EXIF Orientation=6 JPEG -> PNG bakes rotation into pixel dimensions
        import struct
        rot_src = self.dir_path / "rot6.jpg"
        subprocess.run(["magick", "-size", "32x16", "xc:blue", str(rot_src)], check=True)
        tiff = (
            b"II" + struct.pack("<HI", 42, 8)
            + struct.pack("<H", 1)
            + struct.pack("<HHII", 0x0112, 3, 1, 6)
            + struct.pack("<I", 0)
        )
        app1_payload = b"Exif\x00\x00" + tiff
        app1_seg = b"\xff\xe1" + struct.pack(">H", len(app1_payload) + 2) + app1_payload
        raw_jpg = rot_src.read_bytes()
        rot_src.write_bytes(raw_jpg[:2] + app1_seg + raw_jpg[2:])
        ok, err = image.convert_image(rot_src, "PNG", strip_metadata=False)
        self.assertTrue(ok, err)
        rot_out = self.dir_path / "rot6.png"
        dims = subprocess.run(
            ["magick", "identify", "-format", "%wx%h", str(rot_out)],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        self.assertEqual(dims, "16x32")

        # 4. SDR sRGB PNG -> JPG stays sRGB
        srgb_src = self.dir_path / "srgb_sample.png"
        subprocess.run(["magick", "-size", "24x24", "xc:rgb(50,120,200)", str(srgb_src)], check=True)
        ok, err = image.convert_image(srgb_src, "JPG", strip_metadata=True)
        self.assertTrue(ok, err)
        srgb_out = self.dir_path / "srgb_sample.jpg"
        sips_srgb = subprocess.run(["sips", "-g", "profile", str(srgb_out)], capture_output=True, text=True, check=True).stdout
        self.assertIn("sRGB", sips_srgb)

    def test_read_jpeg_exif_orientation_parses_ifd0_tag(self):
        import struct
        # Minimal JPEG with APP1 Exif II header and Orientation=6 (0x0112)
        tiff = (
            b"II" + struct.pack("<HI", 42, 8)
            + struct.pack("<H", 1)
            + struct.pack("<HHII", 0x0112, 3, 1, 6)
            + struct.pack("<I", 0)
        )
        app1_payload = b"Exif\x00\x00" + tiff
        jpeg_bytes = b"\xff\xd8\xff\xe1" + struct.pack(">H", len(app1_payload) + 2) + app1_payload + b"\xff\xd9"
        p = self.dir_path / "orient6.jpg"
        p.write_bytes(jpeg_bytes)
        self.assertEqual(image._read_jpeg_exif_orientation(p), 6)

    def test_ocr_tesseract_and_gs_use_resolved_paths(self):
        real_dir = self.dir_path / "real_dir"
        real_dir.mkdir()
        link_dir = self.dir_path / "link_dir"
        link_dir.symlink_to(real_dir)

        img = link_dir / "scan.png"
        img.write_bytes(b"fake png")

        with patch("modules.ocr.shutil.which", side_effect=lambda cmd: "/usr/bin/tesseract" if cmd == "tesseract" else None), \
             patch("modules.ocr.run_command_output", return_value=(0, "hello", "")) as mock_cmd:
            text = ocr._ocr_tesseract(img)
            self.assertEqual(text, "hello")
            called_args = mock_cmd.call_args[0][0]
            self.assertEqual(called_args[1], str(img.resolve()))

        pdf_file = link_dir / "doc.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n")
        temp_sub = real_dir / "gs_tmp"
        temp_sub.mkdir()
        temp_link = link_dir / "gs_tmp_link"
        temp_link.symlink_to(temp_sub)

        def fake_gs(cmd, *args, **kwargs):
            (temp_sub / "page_0001.png").write_bytes(b"png")
            return True, ""

        with patch("modules.ocr.tempfile.mkdtemp", return_value=str(temp_link)), \
             patch("modules.ocr.shutil.which", side_effect=lambda cmd: "/usr/bin/gs" if cmd == "gs" else None), \
             patch("modules.ocr.run_command", side_effect=fake_gs) as mock_gs:
            _, pngs = ocr._convert_pdf_to_temp_images(pdf_file)
            self.assertEqual(len(pngs), 1)
            gs_cmd = mock_gs.call_args[0][0]
            resolved_tmp = str(temp_link.resolve())
            self.assertIn(f"--permit-file-write={resolved_tmp}/*", gs_cmd)
            self.assertIn(f"-sOUTPUTFILE={resolved_tmp}/page_%04d.png", gs_cmd)

    def test_encrypted_and_corrupt_pdf_ocr_rejected_before_sips(self):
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
                with self.assertRaises(RuntimeError) as cm:
                    ocr._convert_pdf_to_temp_images(enc_pdf)
                self.assertIn("encrypted or password-protected PDF", str(cm.exception))

            with patch("modules.ocr.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c in ("sips", "tesseract") else None), \
                 patch("modules.ocr.run_command", side_effect=AssertionError("sips must not run on encrypted PDF")):
                with self.assertRaises(RuntimeError) as cm_sips:
                    ocr._convert_pdf_to_temp_images(enc_pdf)
                self.assertIn("encrypted or password-protected PDF", str(cm_sips.exception))

            corrupt_pdf = self.dir_path / "corrupt.pdf"
            corrupt_pdf.write_bytes(b"%PDF-1.4\nnot valid pdf content\n")

            def fake_gs_corrupt(cmd, *args, **kwargs):
                if cmd[0] == "gs":
                    LAST_COMMAND_STDERR.set("")
                    LAST_COMMAND_STDOUT.set("   **** Error: Couldn't initialise file.")
                    return True, ""
                if cmd[0] == "sips":
                    raise AssertionError("sips fallback must not mask gs failure on unreadable PDF")
                return False, "unexpected"

            with patch("modules.ocr.shutil.which", side_effect=fake_which), \
                 patch("modules.ocr.run_command", side_effect=fake_gs_corrupt):
                with self.assertRaises(RuntimeError) as cm_corrupt:
                    ocr._convert_pdf_to_temp_images(corrupt_pdf)
                self.assertIn("Could not render PDF pages for OCR", str(cm_corrupt.exception))
        finally:
            LAST_COMMAND_STDERR.set("")
            LAST_COMMAND_STDOUT.set("")


class TestVideoAudioAndHwaccel(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_gif_uses_palettegen_and_paletteuse_real_ffmpeg(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed")

        src_mp4 = self.dir_path / "sample.mp4"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "lavfi",
                "-i", "testsrc=size=160x120:rate=10:duration=0.5",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(src_mp4),
            ],
            check=True,
        )

        ok, err = video_mod.convert_video(src_mp4, "GIF", fps=8)
        self.assertTrue(ok, err)
        out_gif = src_mp4.with_suffix(".gif")
        self.assertTrue(out_gif.exists())
        self.assertGreater(out_gif.stat().st_size, 0)

        with patch("modules.video.run_command", return_value=(True, "")) as mock_cmd:
            video_mod.convert_video(src_mp4, "GIF", fps=None)
        cmd = mock_cmd.call_args[0][0]
        self.assertIn("-filter_complex", cmd)
        fc = cmd[cmd.index("-filter_complex") + 1]
        self.assertIn("palettegen=reserve_transparent=on:stats_mode=diff", fc)
        self.assertIn("paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", fc)
        self.assertNotIn("fps=", fc)

    def test_stream_copy_remux_real_mkv_to_mp4(self):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg/ffprobe not installed")

        src_mkv = self.dir_path / "clip.mkv"
        subprocess.run(
            [
                "ffmpeg", "-v", "error",
                "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=0.5",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", "-y", str(src_mkv),
            ],
            check=True,
        )

        ok, err = video_mod.convert_video(src_mkv, "MP4")
        self.assertTrue(ok, err)
        out_mp4 = src_mkv.with_suffix(".mp4")
        self.assertTrue(out_mp4.exists())

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "json", str(out_mp4)],
            capture_output=True, text=True, check=True,
        )
        codecs = [s["codec_name"] for s in json.loads(probe.stdout)["streams"]]
        self.assertEqual(codecs, ["h264", "aac"])

    def test_stream_copy_skipped_for_incompatible_codecs_or_overrides_and_falls_back(self):
        src_webm = self.dir_path / "clip.webm"
        src_webm.write_bytes(b"webm")

        with patch("modules.video._probe_stream_codecs", return_value=({"vp9"}, {"opus"})), \
             patch("modules.video.get_video_encoder", return_value=("libx264", ["-pix_fmt", "yuv420p"], "x264")), \
             patch("modules.video.run_command", return_value=(True, "")) as mock_cmd:
            ok, _ = video_mod.convert_video(src_webm, "MP4")
        self.assertTrue(ok)
        self.assertNotIn("-c", mock_cmd.call_args[0][0])

        src_mkv = self.dir_path / "h264.mkv"
        src_mkv.write_bytes(b"mkv")
        with patch("modules.video._probe_stream_codecs", return_value=({"h264"}, {"aac"})), \
             patch("modules.video.get_video_encoder", return_value=("libx264", ["-pix_fmt", "yuv420p"], "x264")), \
             patch("modules.video.run_command", side_effect=[(False, "mux fail"), (True, "")]) as mock_cmd:
            ok, _ = video_mod.convert_video(src_mkv, "MP4")
        self.assertTrue(ok)
        self.assertEqual(mock_cmd.call_count, 2)
        self.assertEqual(mock_cmd.call_args_list[0][0][0][-3:-1], ["-c", "copy"])
        self.assertIn("libx264", mock_cmd.call_args_list[1][0][0])

    def test_videotoolbox_quality_and_vaapi_pre_input_ordering(self):
        with patch("customs.hwaccel.detect_capabilities", return_value={"videotoolbox": True, "nvenc": False, "qsv": False, "vaapi": False}):
            enc, flags, _ = hwaccel.get_video_encoder("MP4", "auto")
        self.assertEqual(enc, "h264_videotoolbox")
        self.assertIn("-q:v", flags)
        self.assertNotIn("-b:v", flags)
        self.assertEqual(flags[flags.index("-allow_sw") + 1], "0")

        src = self.dir_path / "in.avi"
        src.write_bytes(b"avi")
        with patch("modules.video._probe_stream_codecs", return_value=(None, None)), \
             patch("modules.video.get_video_encoder", return_value=("h264_videotoolbox", ["-allow_sw", "0", "-q:v", "65", "-pix_fmt", "yuv420p"], "vt")), \
             patch("modules.video.run_command", return_value=(True, "")) as mock_cmd:
            video_mod.convert_video(src, "MP4", bitrate="2M")
        vt_cmd = mock_cmd.call_args[0][0]
        self.assertNotIn("-q:v", vt_cmd)
        self.assertEqual(vt_cmd[vt_cmd.index("-b:v") + 1], "2M")

        with patch("customs.hwaccel.detect_capabilities", return_value={"videotoolbox": False, "nvenc": False, "qsv": False, "vaapi": True}):
            enc_vaapi, flags_vaapi, _ = hwaccel.get_video_encoder("MP4", "auto")
        self.assertEqual(enc_vaapi, "h264_vaapi")
        self.assertEqual(flags_vaapi, [])

        with patch("modules.video._probe_stream_codecs", return_value=(None, None)), \
             patch("modules.video.get_video_encoder", return_value=("h264_vaapi", [], "vaapi")), \
             patch("modules.video.run_command", return_value=(True, "")) as mock_vcmd:
            video_mod.convert_video(src, "MP4")
        vcmd = mock_vcmd.call_args[0][0]
        self.assertLess(vcmd.index("-vaapi_device"), vcmd.index("-i"))
        self.assertIn("format=nv12,hwupload", vcmd[vcmd.index("-vf") + 1])

    def test_detect_capabilities_requires_dri_node_for_vaapi(self):
        hwaccel._cached_capabilities = None
        fake_res = MagicMock(returncode=0, stdout=" V..... h264_vaapi\n")
        try:
            with patch.object(hwaccel, "CACHE_FILE", self.dir_path / "missing_hwcache.json"), \
                 patch("subprocess.run", return_value=fake_res), \
                 patch("customs.hwaccel.Path.exists", return_value=False):
                caps = hwaccel.detect_capabilities(force_refresh=True)
            self.assertFalse(caps["vaapi"])
        finally:
            hwaccel._cached_capabilities = None

    def test_hwaccel_decode_flags_avi_support_and_worker_caps(self):
        with patch("customs.hwaccel.detect_capabilities", return_value={"videotoolbox": True, "nvenc": False, "qsv": False, "vaapi": False}):
            enc, flags, _ = hwaccel.get_video_encoder("AVI", "auto")
        self.assertEqual(enc, "h264_videotoolbox")
        self.assertEqual(flags[flags.index("-allow_sw") + 1], "0")
        pre, vf, post = hwaccel.get_hwaccel_cmd_parts(enc, flags)
        self.assertEqual(pre, [])
        self.assertEqual(vf, [])
        self.assertIn("-q:v", post)

        self.assertEqual(hwaccel.get_hwaccel_cmd_parts("h264_nvenc", [])[0], ["-hwaccel", "cuda"])
        self.assertEqual(hwaccel.get_hwaccel_cmd_parts("h264_qsv", [])[0], ["-hwaccel", "qsv"])

        with patch("multiprocessing.cpu_count", return_value=16):
            self.assertEqual(hwaccel.get_optimal_workers(10, is_gpu_heavy=True), 4)
            self.assertEqual(hwaccel.get_optimal_workers(10, is_stt=True), 2)
            self.assertEqual(hwaccel.get_optimal_workers(10, is_gpu_heavy=False), 10)
            self.assertEqual(hwaccel.get_optimal_workers(10, is_gpu_heavy=True, requested_jobs=6), 6)

    def test_detect_capabilities_thread_safe_single_probe(self):
        hwaccel._cached_capabilities = None
        fake_res = MagicMock(returncode=0, stdout=" V..... h264_videotoolbox\n")
        try:
            with patch.object(hwaccel, "CACHE_FILE", self.dir_path / "missing_hwcache.json"), \
                 patch("subprocess.run", return_value=fake_res) as mock_run:
                results = []
                barrier = threading.Barrier(4)

                def worker():
                    barrier.wait()
                    results.append(hwaccel.detect_capabilities())

                threads = [threading.Thread(target=worker) for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                self.assertEqual(len(results), 4)
                self.assertTrue(all(r["videotoolbox"] for r in results))
                mock_run.assert_called_once()
        finally:
            hwaccel._cached_capabilities = None

    def test_convert_video_avi_uses_hwaccel_and_fast_software_fallback(self):
        src_mov = self.dir_path / "clip.mov"
        src_mov.write_bytes(b"mov")

        with patch("modules.video.get_video_encoder", return_value=("h264_videotoolbox", ["-allow_sw", "0", "-q:v", "65", "-pix_fmt", "yuv420p"], "vt")) as mock_enc, \
             patch("modules.video.run_command", side_effect=[(False, "vt fail"), (True, "")]) as mock_cmd:
            ok, err = video_mod.convert_video(src_mov, "AVI", fps=30, bitrate="2M")
        self.assertTrue(ok, err)
        mock_enc.assert_called_once_with("AVI", "auto")
        self.assertEqual(mock_cmd.call_count, 2)
        hw_cmd = mock_cmd.call_args_list[0][0][0]
        sw_cmd = mock_cmd.call_args_list[1][0][0]
        self.assertIn("h264_videotoolbox", hw_cmd)
        self.assertEqual(hw_cmd[hw_cmd.index("-r") + 1], "30")
        self.assertEqual(hw_cmd[hw_cmd.index("-b:v") + 1], "2M")
        self.assertIn("libx264", sw_cmd)
        self.assertEqual(sw_cmd[sw_cmd.index("-preset") + 1], "fast")
        self.assertEqual(sw_cmd[sw_cmd.index("-r") + 1], "30")
        self.assertEqual(sw_cmd[sw_cmd.index("-b:v") + 1], "2M")

    def test_mov_to_mp4_stream_copy_hevc_tag_and_hybrid_pcm_audio(self):
        src_mov = self.dir_path / "capture.mov"
        src_mov.write_bytes(b"mov")

        # 1. H.264 + AAC -> full stream copy with -map 0:v -map 0:a?
        with patch("modules.video._probe_stream_codecs", return_value=({"h264"}, {"aac"})), \
             patch("modules.video.run_command", return_value=(True, "")) as mock_cmd:
            ok, err = video_mod.convert_video(src_mov, "MP4")
        self.assertTrue(ok, err)
        cmd_h264 = mock_cmd.call_args[0][0]
        self.assertIn("-map", cmd_h264)
        self.assertEqual(cmd_h264[-3:-1], ["-c", "copy"])
        self.assertNotIn("-tag:v", cmd_h264)

        # 2. HEVC + AAC -> full stream copy with -tag:v hvc1 before -c copy
        with patch("modules.video._probe_stream_codecs", return_value=({"hevc"}, {"aac"})), \
             patch("modules.video.run_command", return_value=(True, "")) as mock_cmd:
            ok, err = video_mod.convert_video(src_mov, "MP4")
        self.assertTrue(ok, err)
        cmd_hevc = mock_cmd.call_args[0][0]
        self.assertEqual(cmd_hevc[cmd_hevc.index("-tag:v") + 1], "hvc1")
        self.assertEqual(cmd_hevc[-3:-1], ["-c", "copy"])

        # 3. H.264 + pcm_s16le -> hybrid copy (-c:v copy -c:a aac)
        with patch("modules.video._probe_stream_codecs", return_value=({"h264"}, {"pcm_s16le"})), \
             patch("modules.video.run_command", return_value=(True, "")) as mock_cmd:
            ok, err = video_mod.convert_video(src_mov, "MP4")
        self.assertTrue(ok, err)
        cmd_hybrid = mock_cmd.call_args[0][0]
        self.assertEqual(cmd_hybrid[cmd_hybrid.index("-c:v") + 1], "copy")
        self.assertEqual(cmd_hybrid[cmd_hybrid.index("-c:a") + 1], "aac")
        self.assertIn("-map", cmd_hybrid)

    def test_mov_pcm_to_mp4_hybrid_copy_real_ffmpeg(self):
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg/ffprobe not installed")

        src_mov = self.dir_path / "pcm_clip.mov"
        subprocess.run(
            [
                "ffmpeg", "-v", "error",
                "-f", "lavfi", "-i", "color=c=green:s=160x120:d=0.5",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "pcm_s16le", "-shortest", "-y", str(src_mov),
            ],
            check=True,
        )

        with patch("modules.video.get_video_encoder", side_effect=AssertionError("Should not re-encode video")):
            ok, err = video_mod.convert_video(src_mov, "MP4")
        self.assertTrue(ok, err)
        out_mp4 = src_mov.with_suffix(".mp4")
        self.assertTrue(out_mp4.exists())

        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "json", str(out_mp4)],
            capture_output=True, text=True, check=True,
        )
        codecs = [s["codec_name"] for s in json.loads(probe.stdout)["streams"]]
        self.assertEqual(codecs, ["h264", "aac"])

    def test_video_fps_bitrate_and_ogg_audio(self):
        src_video = self.dir_path / "clip.mp4"
        src_video.touch()

        with patch("modules.video.run_command", return_value=(True, "")) as mock_cmd:
            success, _ = video_mod.convert_video(src_video, "MP4", fps=60, bitrate="4M")
            self.assertTrue(success)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertIn("-r", cmd_args)
            self.assertEqual(cmd_args[cmd_args.index("-r") + 1], "60")
            self.assertIn("-b:v", cmd_args)
            self.assertEqual(cmd_args[cmd_args.index("-b:v") + 1], "4M")

        with patch("modules.video.run_command", return_value=(True, "")) as mock_cmd:
            success, _ = video_mod.convert_video(src_video, "OGG")
            self.assertTrue(success)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertIn("-vn", cmd_args)
            self.assertTrue("libvorbis" in cmd_args or "libopus" in cmd_args)

    def test_bitrate_normalization(self):
        src_wav = self.dir_path / "clip.wav"
        src_wav.touch()

        with patch("modules.audio.run_command", return_value=(True, "")) as mock_cmd:
            success, _ = audio_mod.convert_audio(src_wav, "MP3", bitrate="256000")
            self.assertTrue(success)
            cmd1 = mock_cmd.call_args[0][0]
            self.assertIn("256k", cmd1)
            self.assertNotIn("256000k", cmd1)

            success2, _ = audio_mod.convert_audio(src_wav, "MP3", bitrate="256k")
            self.assertTrue(success2)
            cmd2 = mock_cmd.call_args[0][0]
            self.assertIn("256k", cmd2)

    def test_bitrate_megabit_and_zero_normalization(self):
        for raw, expected in [("0.256M", "256k"), ("1M", "1000k"), ("1m", "1000k")]:
            ok, val = audio_mod.parse_audio_bitrate(raw)
            self.assertTrue(ok)
            self.assertEqual(val, expected)

        for bad in ("0k", "0", "-128k"):
            ok, val = audio_mod.parse_audio_bitrate(bad)
            self.assertFalse(ok)
            self.assertIsNone(val)

    def test_audio_bitrate_applied_to_m4a_ogg_aac(self):
        src_wav = self.dir_path / "test.wav"
        src_wav.touch()

        with patch("modules.audio.run_command", return_value=(True, "")) as mock_cmd:
            for target_fmt, expected_br in [("M4A", "320k"), ("OGG", "128k"), ("AAC", "256k")]:
                audio_mod.convert_audio(src_wav, target_fmt, bitrate=expected_br)
                cmd = mock_cmd.call_args[0][0]
                self.assertIn("-b:a", cmd)
                self.assertIn(expected_br, cmd)

        src_mp4 = self.dir_path / "test.mp4"
        src_mp4.touch()
        with patch("modules.video.run_command", return_value=(True, "")) as mock_video_cmd:
            for target_fmt, expected_br in [("M4A", "192k"), ("OGG", "128k")]:
                video_mod.convert_video(src_mp4, target_fmt, bitrate=expected_br)
                cmd = mock_video_cmd.call_args[0][0]
                self.assertIn("-b:a", cmd)
                self.assertIn(expected_br, cmd)


class TestDocumentsAndPDF(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_pandoc_markdown_resource_path_and_cwd(self):
        md_file = self.dir_path / "article.md"
        md_file.write_text("# Article\n![Image](assets/logo.png)")

        def fake_pandoc(cmd, cwd=None):
            if "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).touch()
            return True, ""

        with patch("modules.doc.run_command", side_effect=fake_pandoc) as mock_cmd:
            success, _ = doc.convert_markdown(md_file, "PDF")
            self.assertTrue(success)
            cmd_args = mock_cmd.call_args[0][0]
            cwd_arg = mock_cmd.call_args[1].get("cwd")
            self.assertIn(f"--resource-path={self.dir_path.resolve()}", cmd_args)
            self.assertEqual(Path(cwd_arg).resolve(), self.dir_path.resolve())

        with patch("modules.doc.run_command", side_effect=fake_pandoc) as mock_cmd:
            success, _ = doc.convert_markdown(md_file, "HTML")
            self.assertTrue(success)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertIn("--embed-resources", cmd_args)
            self.assertIn("--standalone", cmd_args)

    def test_pandoc_html_resource_path_and_cwd(self):
        html_file = self.dir_path / "document.html"
        html_file.write_text("<html><body><p>Hello</p></body></html>")

        def fake_pandoc(cmd, cwd=None):
            if "-o" in cmd:
                Path(cmd[cmd.index("-o") + 1]).touch()
            return True, ""

        with patch("modules.doc.run_command", side_effect=fake_pandoc) as mock_cmd:
            ok, _ = doc.convert_html(html_file, target_ext="DOCX")
            self.assertTrue(ok)
            cmd_args = mock_cmd.call_args[0][0]
            cwd_arg = mock_cmd.call_args[1].get("cwd")
            self.assertEqual(cwd_arg, str(html_file.parent.resolve()))
            resource_arg = [a for a in cmd_args if a.startswith("--resource-path=")]
            self.assertTrue(len(resource_arg) > 0)
            self.assertEqual(resource_arg[0], f"--resource-path={html_file.parent.resolve()}")

    def test_doc_libreoffice_uses_isolated_profile_and_retries_transient_empty_output(self):
        docx_file = self.dir_path / "sample.docx"
        docx_file.write_bytes(b"dummy docx")

        soffice_cmds = []
        pandoc_called = []

        def fake_run_cmd(cmd, cwd=None):
            if cmd[0] == "soffice" or cmd[0].endswith("soffice"):
                soffice_cmds.append(cmd)
                if len(soffice_cmds) == 2:
                    outdir = Path(cmd[cmd.index("--outdir") + 1])
                    src = Path(cmd[-1])
                    (outdir / f"{src.stem}.pdf").write_bytes(b"%PDF-1.4\nlibreoffice\n")
                return True, ""
            if "pandoc" in cmd[0]:
                pandoc_called.append(cmd)
                return True, ""
            return False, "unknown"

        with patch("modules.doc._get_soffice_path", return_value="soffice"), \
             patch("modules.doc.run_command", side_effect=fake_run_cmd):
            success, err = doc.convert_office(docx_file, "PDF")
            self.assertTrue(success, err)
            self.assertEqual(len(soffice_cmds), 2)
            self.assertEqual(pandoc_called, [])
            profiles = []
            for cmd in soffice_cmds:
                self.assertIn("--headless", cmd)
                self.assertIn("--norestore", cmd)
                self.assertIn("--nodefault", cmd)
                self.assertIn("--nofirststartwizard", cmd)
                prof_args = [a for a in cmd if a.startswith("-env:UserInstallation=file://")]
                self.assertEqual(len(prof_args), 1)
                profiles.append(prof_args[0])
            self.assertNotEqual(profiles[0], profiles[1])
            self.assertTrue((self.dir_path / "sample.pdf").exists())

    def test_doc_libreoffice_persistent_failure_does_not_fallback_to_pandoc(self):
        docx_file = self.dir_path / "sample.docx"
        docx_file.write_bytes(b"dummy docx")

        soffice_calls = 0
        pandoc_called = False

        def fake_run_cmd(cmd, cwd=None):
            nonlocal soffice_calls, pandoc_called
            if cmd[0] == "soffice" or cmd[0].endswith("soffice"):
                soffice_calls += 1
                return True, ""
            if "pandoc" in cmd[0]:
                pandoc_called = True
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"%PDF-1.4\ntypst\n")
                return True, ""
            return False, "unknown"

        with patch("modules.doc._get_soffice_path", return_value="soffice"), \
             patch("modules.doc.run_command", side_effect=fake_run_cmd):
            success, err = doc.convert_office(docx_file, "PDF")
            self.assertFalse(success)
            self.assertEqual(soffice_calls, 2)
            self.assertFalse(pandoc_called)
            self.assertIn("LibreOffice", err)
            self.assertFalse((self.dir_path / "sample.pdf").exists())

    def test_doc_without_libreoffice_requires_libreoffice_and_direct_call_falls_back(self):
        docx_file = self.dir_path / "sample.docx"
        docx_file.write_bytes(b"dummy docx")

        def fake_run_cmd(cmd, cwd=None):
            if "pandoc" in cmd[0]:
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"%PDF-1.4\ntypst\n")
                return True, ""
            return False, "unknown"

        with patch("modules.doc._get_soffice_path", return_value=None), \
             patch("shutil.which", return_value="/usr/bin/fake"), \
             patch("modules.doc.run_command", side_effect=fake_run_cmd):
            self.assertEqual(doc.required_dependencies("DOCX", "PDF"), ["libreoffice"])
            self.assertEqual(doc.required_dependencies("RTF", "PDF"), ["libreoffice"])
            self.assertEqual(doc.required_dependencies("PPTX", "PDF"), ["libreoffice"])
            success, _ = doc.convert_office(docx_file, "PDF")
            self.assertTrue(success)
            self.assertTrue((self.dir_path / "sample.pdf").exists())

    def test_ghostscript_uses_dsafer(self):
        dummy_pdf = self.dir_path / "test.pdf"
        dummy_pdf.touch()

        def fake_gs(cmd, **kwargs):
            for a in cmd:
                if a.startswith("-sOUTPUTFILE="):
                    p_str = a.split("=", 1)[1].replace("%03d", "001")
                    p = Path(p_str)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.touch()
            return True, ""

        with patch("modules.pdf_manip.run_command", side_effect=fake_gs) as mock_cmd:
            success, _ = pdf_manip.convert_pdf_to_image(str(dummy_pdf), "jpg", output_dir=str(self.dir_path / "out"))
            self.assertTrue(success)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertIn("-dSAFER", cmd_args)
            self.assertNotIn("-dNOSAFER", cmd_args)
            permit_read = [a for a in cmd_args if a.startswith("--permit-file-read=")]
            self.assertTrue(len(permit_read) > 0)

    def test_pdf_to_images_cleans_stale_pages(self):
        dummy_pdf = self.dir_path / "doc.pdf"
        dummy_pdf.touch()
        img_dir = self.dir_path / "doc_images"
        img_dir.mkdir()
        stale1 = img_dir / "page_001.jpg"
        stale2 = img_dir / "page_002.jpg"
        stale3 = img_dir / "page_003.jpg"
        stale1.touch()
        stale2.touch()
        stale3.touch()

        def fake_gs(cmd):
            out_patt = next((a.split("=", 1)[1] for a in cmd if a.startswith("-sOUTPUTFILE=")), None)
            if out_patt:
                p = Path(out_patt.replace("%03d", "001"))
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
            else:
                (img_dir / "page_001.jpg").touch()
            return True, ""

        with patch("modules.pdf_manip.run_command", side_effect=fake_gs):
            pdf_manip.convert_pdf_to_image(str(dummy_pdf), "jpg", output_dir=str(img_dir))
            self.assertTrue(stale1.exists())
            self.assertFalse(stale2.exists())
            self.assertFalse(stale3.exists())

    def test_pdf_to_images_failure_preserves_existing_pages(self):
        dummy_pdf = self.dir_path / "broken.pdf"
        dummy_pdf.touch()
        img_dir = self.dir_path / "preserved_images"
        img_dir.mkdir()
        existing_page = img_dir / "page_001.jpg"
        existing_page.write_text("pre-existing good image content")

        with patch("modules.pdf_manip.run_command", return_value=(False, "Ghostscript syntax error")):
            success, _ = pdf_manip.convert_pdf_to_image(str(dummy_pdf), "jpg", output_dir=str(img_dir))
            self.assertFalse(success)
            self.assertTrue(existing_page.exists())
            self.assertEqual(existing_page.read_text(), "pre-existing good image content")

    def test_pdf_publication_directory_collision_preserves_pages(self):
        src = self.dir_path / "book.pdf"
        src.write_text("dummy-pdf")
        out_dir = self.dir_path / "book_images"
        out_dir.mkdir()

        p1 = out_dir / "page_001.jpg"
        p1.write_text("original page 1")
        p2_dir = out_dir / "page_002.jpg"
        p2_dir.mkdir()
        (p2_dir / "sentinel.txt").write_text("sentinel content")

        def fake_gs(cmd, cwd=None):
            for part in cmd:
                if "-sOUTPUTFILE=" in part:
                    pat = part.split("-sOUTPUTFILE=")[1]
                    staging_p1 = Path(pat.replace("%03d", "001"))
                    staging_p2 = Path(pat.replace("%03d", "002"))
                    staging_p1.parent.mkdir(parents=True, exist_ok=True)
                    staging_p1.write_text("new page 1")
                    staging_p2.write_text("new page 2")
            return True, ""

        with patch("modules.pdf_manip.run_command", side_effect=fake_gs):
            success, err = pdf_manip.convert_pdf_to_image(src, "JPG", output_dir=out_dir)
            self.assertFalse(success)
            self.assertIn("Destination conflict", err)
            self.assertTrue(p1.exists())
            self.assertEqual(p1.read_text(), "original page 1")
            self.assertTrue((p2_dir / "sentinel.txt").exists())

    def test_pdf_publication_rollback_on_failure(self):
        src = self.dir_path / "doc.pdf"
        src.touch()
        out_dir = self.dir_path / "rollback_pages"
        out_dir.mkdir()

        p1 = out_dir / "page_001.jpg"
        p2 = out_dir / "page_002.jpg"
        p1.write_text("orig page 1")
        p2.write_text("orig page 2")

        def fake_gs(cmd):
            out_part = next((a for a in cmd if "-sOUTPUTFILE=" in a), None)
            if out_part:
                pat = out_part.split("-sOUTPUTFILE=")[1]
                s1 = Path(pat.replace("%03d", "001"))
                s2 = Path(pat.replace("%03d", "002"))
                s1.parent.mkdir(parents=True, exist_ok=True)
                s1.write_text("new page 1")
                s2.write_text("new page 2")
            return True, ""

        orig_replace = os.replace
        call_count = [0]

        def faulty_replace(src_p, dst_p):
            if "old_backup" not in str(src_p) and "old_backup" not in str(dst_p):
                call_count[0] += 1
                if call_count[0] == 2:
                    raise OSError("Simulated disk error or locked destination")
            return orig_replace(src_p, dst_p)

        with patch("modules.pdf_manip.run_command", side_effect=fake_gs), \
             patch("modules.pdf_manip.os.replace", side_effect=faulty_replace):
            success, err = pdf_manip.convert_pdf_to_image(src, "JPG", output_dir=out_dir)
            self.assertFalse(success)
            self.assertIn("Failed to publish new pages", err)
            self.assertTrue(p1.exists())
            self.assertEqual(p1.read_text(), "orig page 1")
            self.assertTrue(p2.exists())
            self.assertEqual(p2.read_text(), "orig page 2")

    def test_pdf_staging_cleanup_force_removes_immutable_files(self):
        staging_dir = self.dir_path / ".tmp_staging_test_cleanup"
        staging_dir.mkdir()
        page_file = staging_dir / "page_001.jpg"
        page_file.write_text("test page bytes")

        try:
            page_file.chmod(stat.S_IREAD)
            if hasattr(os, "chflags") and hasattr(stat, "UF_IMMUTABLE"):
                try:
                    os.chflags(str(page_file), stat.UF_IMMUTABLE)
                except Exception:
                    pass
        except Exception:
            pass

        pdf_manip._force_remove_staging(staging_dir)
        self.assertFalse(staging_dir.exists())

    def test_pdf_to_images_empty_output_returns_false(self):
        dummy_pdf = self.dir_path / "corrupt.pdf"
        dummy_pdf.touch()

        with patch("modules.pdf_manip.run_command", return_value=(True, "")):
            ok, err = pdf_manip.convert_pdf_to_image(str(dummy_pdf), "jpg", output_dir=str(self.dir_path / "out"))
            self.assertFalse(ok)
            self.assertIn("Ghostscript generated no page images", err)

    def test_pdf_to_images_resolves_symlinked_output_dir_for_gs_safer(self):
        real_parent = self.dir_path / "real_out"
        real_parent.mkdir()
        link_parent = self.dir_path / "link_out"
        link_parent.symlink_to(real_parent)
        dummy_pdf = self.dir_path / "doc.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4\n")
        captured_cmds = []

        def fake_gs(cmd, cwd=None):
            captured_cmds.append(cmd)
            out_arg = next(a for a in cmd if a.startswith("-sOUTPUTFILE="))
            out_path = Path(out_arg.split("=", 1)[1].replace("%03d", "001"))
            out_path.write_bytes(b"jpg")
            return True, ""

        with patch("modules.pdf_manip.run_command", side_effect=fake_gs):
            ok, err = pdf_manip.convert_pdf_to_image(str(dummy_pdf), "jpg", output_dir=str(link_parent))
        self.assertTrue(ok, err)
        permit_write = next(a for a in captured_cmds[0] if a.startswith("--permit-file-write=")).split("=", 1)[1]
        out_file = next(a for a in captured_cmds[0] if a.startswith("-sOUTPUTFILE=")).split("=", 1)[1]
        self.assertTrue(out_file.startswith(permit_write[:-1]))


class TestSTT(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_stt_markdown_fails_when_no_transcript_produced(self):
        dummy_wav = self.dir_path / "speech.wav"
        dummy_wav.write_bytes(b"RIFF" + b"\x00" * 36)

        with patch("modules.stt.find_whisper_binary", return_value="/usr/local/bin/whisper-cli"), \
             patch("modules.stt.extract_audio_for_stt", return_value=dummy_wav), \
             patch("modules.stt.get_model_path", return_value=self.dir_path / "model.bin"), \
             patch("modules.stt.run_command", return_value=(True, "")):
            ok, err = stt_mod.convert_audio_to_text(dummy_wav, target_ext="MD", model="base")
            self.assertFalse(ok)
            self.assertIn("Whisper failed to produce MD output", err)

    def test_stt_preserves_stderr_when_no_output_created(self):
        audio_f = self.dir_path / "speech.wav"
        audio_f.touch()

        with patch("modules.stt.find_whisper_binary", return_value="/usr/bin/whisper-cli"), \
             patch("modules.stt.extract_audio_for_stt", return_value=audio_f), \
             patch("modules.stt.get_model_path", return_value=Path("/tmp/model.bin")), \
             patch("modules.stt.run_command", return_value=(True, "error: unknown language 'invalid_lang'")):
            ok, err = stt_mod.convert_audio_to_text(audio_f, target_ext="TXT", model="base", language="invalid_lang")
            self.assertFalse(ok)
            self.assertIn("error: unknown language 'invalid_lang'", err)

    def test_stt_whisper_preserves_stderr_on_exit_zero(self):
        audio_file = self.dir_path / "speech.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 36)

        def fake_run_whisper(cmd, cwd=None):
            if cmd[0] == "ffmpeg":
                Path(cmd[-1]).touch()
                return True, ""
            LAST_COMMAND_STDERR.set("error: unknown language 'elvish'")
            return True, ""

        try:
            with patch("modules.stt.shutil.which", return_value="/bin/ffmpeg"), \
                 patch("modules.stt.find_whisper_binary", return_value="/bin/whisper-cli"), \
                 patch("modules.stt.get_model_path", return_value=self.dir_path / "model.bin"), \
                 patch("modules.stt.run_command", side_effect=fake_run_whisper):
                success, err = stt_mod.convert_audio_to_text(audio_file, "TXT", language="elvish")
                self.assertFalse(success)
                self.assertIn("error: unknown language 'elvish'", err)
        finally:
            LAST_COMMAND_STDERR.set("")

    def test_stt_normalize_model_name_turbo_aliases(self):
        self.assertEqual(stt_mod.normalize_model_name("large-v3-turbo"), "turbo")
        self.assertEqual(stt_mod.normalize_model_name("large-turbo"), "turbo")

    def test_stt_retries_with_no_gpu_on_metal_failure(self):
        audio_file = self.dir_path / "speech.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 36)
        whisper_cmds = []

        def fake_run(cmd, cwd=None):
            whisper_cmds.append(cmd)
            if "-ng" not in cmd:
                return False, "Process terminated by signal 11: ggml_metal_buffer_init failed"
            of_idx = cmd.index("-of")
            Path(cmd[of_idx + 1] + ".txt").write_text("Fallback CPU transcript", encoding="utf-8")
            return True, ""

        with patch("modules.stt.find_whisper_binary", return_value="/bin/whisper-cli"), \
             patch("modules.stt.extract_audio_for_stt", return_value=audio_file), \
             patch("modules.stt.get_model_path", return_value=self.dir_path / "model.bin"), \
             patch("modules.stt.run_command", side_effect=fake_run):
            ok, err = stt_mod.convert_audio_to_text(audio_file, "TXT", model="base")
        self.assertTrue(ok, err)
        self.assertEqual(len(whisper_cmds), 2)
        self.assertIn("-ng", whisper_cmds[1])
        self.assertEqual((self.dir_path / "speech.txt").read_text(encoding="utf-8"), "Fallback CPU transcript")


class TestConversionsIntegration(unittest.TestCase):
    """Integration tests verifying actual orchestration boundaries and subprocess execution."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)
        self.conv = Converter()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_markdown_to_txt_real(self):
        md_file = self.dir_path / "sample.md"
        md_file.write_text("# Convergent Docs\n\n**Local** conversion tool.")

        ok, err = self.conv.convert_markdown(md_file, "TXT")
        self.assertTrue(ok, f"Markdown to TXT failed: {err}")

        txt_output = self.dir_path / "sample.txt"
        self.assertTrue(txt_output.exists())
        self.assertIn("Convergent Docs", txt_output.read_text())

    @unittest.skipUnless(
        bool(shutil.which("typst") or shutil.which("pandoc")),
        "Neither Typst nor Pandoc installed",
    )
    def test_markdown_to_pdf_formatted_real(self):
        md_file = self.dir_path / "document.md"
        md_file.write_text("# Chapter 1\n\nThis is a *real* formatted test document.")

        ok, err = self.conv.convert_markdown(md_file, "PDF", md_pdf_mode="formatted")
        self.assertTrue(ok, f"Markdown to PDF failed: {err}")

        pdf_output = self.dir_path / "document.pdf"
        self.assertTrue(pdf_output.exists())
        self.assertGreater(pdf_output.stat().st_size, 100)
        self.assertTrue(pdf_output.read_bytes().startswith(b"%PDF-"))

    @unittest.skipUnless(
        bool(shutil.which("sips") or shutil.which("magick") or shutil.which("convert")),
        "Neither sips nor ImageMagick is available",
    )
    def test_image_png_to_jpg_real(self):
        png_file = self.dir_path / "icon.png"
        if shutil.which("sips"):
            dummy_bmp = self.dir_path / "temp.bmp"
            bmp_header = bytes([
                0x42, 0x4D, 0x3A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x36, 0x00, 0x00, 0x00,
                0x28, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00,
                0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00,
            ])
            dummy_bmp.write_bytes(bmp_header)
            subprocess.run(["sips", "-s", "format", "png", str(dummy_bmp), "--out", str(png_file)], capture_output=True)
        elif shutil.which("magick"):
            subprocess.run(["magick", "-size", "10x10", "xc:blue", str(png_file)], capture_output=True)
        elif shutil.which("convert"):
            subprocess.run(["convert", "-size", "10x10", "xc:blue", str(png_file)], capture_output=True)

        if not png_file.exists():
            self.skipTest("Failed to synthesize test PNG file")

        ok, err = self.conv.convert_image(png_file, "JPG")
        self.assertTrue(ok, f"Image conversion failed: {err}")

        jpg_output = self.dir_path / "icon.jpg"
        self.assertTrue(jpg_output.exists())
        self.assertGreater(jpg_output.stat().st_size, 50)

        ok, err = self.conv.convert_image(png_file, "TIF")
        self.assertTrue(ok, f"Image conversion to TIF failed: {err}")

        tif_output = self.dir_path / "icon.tif"
        self.assertTrue(tif_output.exists())
        self.assertGreater(tif_output.stat().st_size, 50)

    @unittest.skipUnless(bool(shutil.which("ffmpeg")), "FFmpeg is not installed")
    def test_audio_conversion_ffmpeg_real(self):
        wav_file = self.dir_path / "sine.wav"
        res = subprocess.run(
            ["ffmpeg", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5", "-y", "-loglevel", "error", str(wav_file)],
            capture_output=True,
        )
        if res.returncode != 0 or not wav_file.exists():
            self.skipTest("Failed to generate test WAV file with FFmpeg")

        ok, err = self.conv.convert_audio(wav_file, "MP3", bitrate="128k")
        self.assertTrue(ok, f"Audio conversion WAV->MP3 failed: {err}")

        mp3_output = self.dir_path / "sine.mp3"
        self.assertTrue(mp3_output.exists())
        self.assertGreater(mp3_output.stat().st_size, 100)

    @unittest.skipUnless(bool(shutil.which("pandoc")), "Pandoc is not installed")
    def test_html_conversions_real(self):
        html_file = self.dir_path / "page.html"
        html_file.write_text(
            "<!DOCTYPE html><html><head><title>Test Page</title></head>"
            "<body><h1>Convergent HTML Test</h1><p>Testing <b>HTML</b> input support.</p></body></html>"
        )

        ok, err = self.conv.convert_html(html_file, "MD")
        self.assertTrue(ok, f"HTML to MD failed: {err}")
        md_out = self.dir_path / "page.md"
        self.assertTrue(md_out.exists())
        self.assertIn("Convergent HTML Test", md_out.read_text())

        ok, err = self.conv.convert_html(html_file, "TXT")
        self.assertTrue(ok, f"HTML to TXT failed: {err}")
        txt_out = self.dir_path / "page.txt"
        self.assertTrue(txt_out.exists())
        self.assertIn("Convergent HTML Test", txt_out.read_text())

        ok, err = self.conv.convert_html(html_file, "DOCX")
        self.assertTrue(ok, f"HTML to DOCX failed: {err}")
        docx_out = self.dir_path / "page.docx"
        self.assertTrue(docx_out.exists())
        self.assertGreater(docx_out.stat().st_size, 100)

        ok, err = self.conv.convert_office(docx_out, "HTML")
        self.assertTrue(ok, f"DOCX to HTML failed: {err}")
        html_out = self.dir_path / "page.html"
        self.assertTrue(html_out.exists())
        self.assertIn("Convergent HTML Test", html_out.read_text())

    @unittest.skipUnless(
        bool(shutil.which("pandoc") and (shutil.which("typst") or shutil.which("soffice"))),
        "Pandoc and either Typst or LibreOffice required",
    )
    def test_html_to_pdf_real(self):
        html_file = self.dir_path / "report.html"
        html_file.write_text("<html><body><h1>PDF Report</h1><p>Converted from HTML.</p></body></html>")

        ok, err = self.conv.convert_html(html_file, "PDF")
        self.assertTrue(ok, f"HTML to PDF failed: {err}")
        pdf_out = self.dir_path / "report.pdf"
        self.assertTrue(pdf_out.exists())
        self.assertGreater(pdf_out.stat().st_size, 100)
        self.assertTrue(pdf_out.read_bytes().startswith(b"%PDF-"))

    @unittest.skipUnless(bool(shutil.which("sips") or shutil.which("magick")), "Neither sips nor ImageMagick 7 is installed")
    def test_png_to_pdf_batch_real(self):
        import struct
        import zlib

        def chunk(kind, data):
            return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", zlib.crc32(kind + data))

        png = self.dir_path / "pixel.png"
        png.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack("!2I5B", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
            + chunk(b"IEND", b"")
        )
        with patch("customs.file_process.FAILED_RUN_FILE", self.dir_path / "failed.json"):
            outputs = self.conv.process(["PNG"], "PDF", [str(png)], interactive=False, use_cache=False)
        self.assertEqual(outputs, [png.with_suffix(".pdf")])
        self.assertTrue(outputs[0].read_bytes().startswith(b"%PDF-"))

    @unittest.skipUnless(bool(shutil.which("pandoc")), "Pandoc is not installed")
    def test_txt_conversions_real(self):
        txt_file = self.dir_path / "notes.txt"
        txt_file.write_text("Convergent TXT Test\nThis is a plain text file for conversion testing.\n")

        ok, err = self.conv.convert_txt(txt_file, "MD")
        self.assertTrue(ok, f"TXT to MD failed: {err}")
        md_out = self.dir_path / "notes.md"
        self.assertTrue(md_out.exists())
        self.assertIn("Convergent TXT Test", md_out.read_text())

        ok, err = self.conv.convert_txt(txt_file, "HTML")
        self.assertTrue(ok, f"TXT to HTML failed: {err}")
        html_out = self.dir_path / "notes.html"
        self.assertTrue(html_out.exists())
        self.assertIn("Convergent TXT Test", html_out.read_text())

        ok, err = self.conv.convert_txt(txt_file, "DOCX")
        self.assertTrue(ok, f"TXT to DOCX failed: {err}")
        docx_out = self.dir_path / "notes.docx"
        self.assertTrue(docx_out.exists())
        self.assertGreater(docx_out.stat().st_size, 100)

        ok, err = self.conv.convert_txt(txt_file, "RTF")
        self.assertTrue(ok, f"TXT to RTF failed: {err}")
        rtf_out = self.dir_path / "notes.rtf"
        self.assertTrue(rtf_out.exists())
        self.assertGreater(rtf_out.stat().st_size, 50)

    @unittest.skipUnless(
        bool(shutil.which("pandoc") and (shutil.which("typst") or shutil.which("soffice")) or (sys.platform == "darwin")),
        "Pandoc + Typst, LibreOffice, or macOS cupsfilter required",
    )
    def test_txt_to_pdf_real(self):
        txt_file = self.dir_path / "document.txt"
        txt_file.write_text("Convergent Document\nPlain text to PDF conversion test.\n")

        ok, err = self.conv.convert_txt(txt_file, "PDF")
        self.assertTrue(ok, f"TXT to PDF failed: {err}")
        pdf_out = self.dir_path / "document.pdf"
        self.assertTrue(pdf_out.exists())
        self.assertGreater(pdf_out.stat().st_size, 100)
        self.assertTrue(pdf_out.read_bytes().startswith(b"%PDF-"))

    @unittest.skipUnless(
        bool(doc._get_soffice_path() and shutil.which("pandoc")),
        "LibreOffice and Pandoc required for parallel DOCX to PDF test",
    )
    def test_docx_to_pdf_parallel_batch_uses_libreoffice_real(self):
        import concurrent.futures

        docx_files = []
        for idx in range(4):
            txt = self.dir_path / f"batch_{idx}.txt"
            txt.write_text(f"Parallel DOCX test document {idx}\nSecond paragraph.\n")
            ok, err = self.conv.convert_txt(txt, "DOCX")
            self.assertTrue(ok, f"TXT to DOCX failed: {err}")
            docx_files.append(self.dir_path / f"batch_{idx}.docx")

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(lambda p: self.conv.convert_office(p, "PDF"), docx_files))

        for idx, (ok, err) in enumerate(results):
            self.assertTrue(ok, f"Parallel DOCX to PDF failed for item {idx}: {err}")
            pdf_out = self.dir_path / f"batch_{idx}.pdf"
            self.assertTrue(pdf_out.exists())
            pdf_bytes = pdf_out.read_bytes()
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
            self.assertIn(b"LibreOffice", pdf_bytes)
            self.assertNotIn(b"Typst", pdf_bytes)


if __name__ == "__main__":
    unittest.main()
