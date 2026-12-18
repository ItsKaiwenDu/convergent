import json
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

import customs.console as console_mod
from convergent import Converter
from modules import resize


def _make_mp4(path: Path, width: int = 320, height: int = 240, fps: int = 30) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"color=c=blue:s={width}x{height}:r={fps}:d=0.4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        capture_output=True,
        check=True,
    )
    return path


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


def _make_sample_mov(path: Path, width: int = 320, height: int = 240, fps: int = 15, rotate: int = 0) -> Path:
    cmd = ["ffmpeg"]
    if rotate:
        cmd += ["-display_rotation", str(rotate)]
    cmd += [
        "-f", "lavfi",
        "-i", f"color=c=blue:s={width}x{height}:r={fps}:d=0.4",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-metadata", "comment=sample_meta",
        "-y", "-loglevel", "error", str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


class TestResizeCore(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_resize_validation(self):
        with self.assertRaises(ValueError):
            resize.calculate_crop_and_scale(100, 100, "16:9", 0, "crop")
        with self.assertRaises(ValueError):
            resize.calculate_crop_and_scale(100, 100, "16:9", -10, "crop")
        with self.assertRaises(ValueError):
            resize.calculate_crop_and_scale(100, 100, "invalid_ratio", 100, "crop")

    def test_privacy_strip_preserves_icc_color_profile(self):
        source = self.dir_path / "wide-gamut.png"
        source.touch()

        with patch.object(resize, "get_image_dimensions", return_value=(100, 100)), \
             patch.object(resize, "send_to_trash"), \
             patch.object(resize, "run_command", return_value=(True, "")) as mock_run:
            _, success, error, _ = resize.resize_single_file(
                source,
                method="1",
                scale_val=50,
                target_aspect="5",
                strip_metadata=True,
            )

        self.assertTrue(success)
        self.assertEqual(error, "")

        command = mock_run.call_args.args[0]
        self.assertNotIn("-strip", command)
        self.assertIn("+profile", command)
        profile_arg = command[command.index("+profile") + 1]
        self.assertEqual(profile_arg, "exif,iptc,xmp")

    def test_resize_mov_video_dispatches_to_ffmpeg(self):
        dummy_mov = self.dir_path / "clip.mov"
        dummy_mov.touch()

        with patch("modules.resize.get_video_dimensions", return_value=(1920, 1080)) as mock_dims, \
             patch("modules.resize.get_image_dimensions") as mock_img_dims, \
             patch("modules.resize.get_video_encoder", return_value=("h264_videotoolbox", ["-b:v", "8M"], "⚡ VideoToolbox")) as mock_enc, \
             patch("modules.resize.run_command", return_value=(True, "")) as mock_cmd, \
             patch("os.replace"):
            _, success, error, _ = resize.resize_single_file(
                dummy_mov, method="1", scale_val=50.0, target_aspect="5"
            )
            self.assertTrue(success, f"Resize failed: {error}")
            mock_dims.assert_called_once_with(dummy_mov)
            mock_img_dims.assert_not_called()
            mock_enc.assert_called_once_with("MOV", "auto")
            cmd = mock_cmd.call_args[0][0]
            self.assertEqual(cmd[0], "ffmpeg")
            self.assertIn("scale=960:540", cmd[cmd.index("-vf") + 1])
            self.assertIn("h264_videotoolbox", cmd)
            self.assertIn("-c:a", cmd)
            self.assertEqual(cmd[cmd.index("-c:a") + 1], "copy")

    def test_resize_avi_falls_back_to_libx264(self):
        avi = self.dir_path / "fallback.avi"
        avi.write_bytes(b"avi")
        captured_cmds = []

        def fake_run_command(cmd):
            captured_cmds.append(cmd)
            Path(cmd[-1]).write_bytes(b"resized")
            return True, ""

        with patch("modules.resize.get_video_dimensions", return_value=(640, 480)), \
             patch("modules.resize.get_video_encoder", return_value=(None, [], "")), \
             patch("modules.resize.run_command", side_effect=fake_run_command):
            _, ok, err, _ = resize.resize_single_file(avi, "w", 320, "5")
            self.assertTrue(ok, err)
            self.assertIn("libx264", captured_cmds[0])

    def test_resize_vaapi_pre_input_ordering(self):
        mp4 = self.dir_path / "vid.mp4"
        mp4.write_bytes(b"mp4")
        with patch("modules.resize.get_video_dimensions", return_value=(640, 480)), \
             patch("modules.resize.get_video_encoder", return_value=("h264_vaapi", [], "vaapi")), \
             patch("modules.resize.run_command", return_value=(True, "")) as mock_rcmd, \
             patch("shutil.move"):
            resize.resize_single_file(mp4, "1", 50, "5")
        rcmd = mock_rcmd.call_args[0][0]
        self.assertLess(rcmd.index("-vaapi_device"), rcmd.index("-i"))
        self.assertEqual(rcmd.count("-vf"), 1)
        self.assertIn("scale=320:240,format=nv12,hwupload", rcmd[rcmd.index("-vf") + 1])

    def test_parse_resolution(self):
        self.assertEqual(resize.parse_resolution("4K"), 2160)
        self.assertEqual(resize.parse_resolution("4k"), 2160)
        self.assertEqual(resize.parse_resolution("uhd"), 2160)
        self.assertEqual(resize.parse_resolution("2K"), 1440)
        self.assertEqual(resize.parse_resolution("qhd"), 1440)
        self.assertEqual(resize.parse_resolution("8k"), 4320)
        self.assertEqual(resize.parse_resolution("FHD"), 1080)
        self.assertEqual(resize.parse_resolution("HD"), 720)
        self.assertEqual(resize.parse_resolution("sd"), 480)
        self.assertEqual(resize.parse_resolution("144p"), 144)
        self.assertEqual(resize.parse_resolution("1080P"), 1080)
        self.assertEqual(resize.parse_resolution("720px"), 720)
        self.assertEqual(resize.parse_resolution(" 720 p "), 720)
        self.assertEqual(resize.parse_resolution("720"), 720)
        self.assertEqual(resize.parse_resolution(720), 720)

        for bad in (None, True, False, 0, -720, 720.5, "", "   ", "0p", "-1080p", "abc", "720.5p"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                resize.parse_resolution(bad)

    def test_calculate_crop_and_scale_short_edge_resolution(self):
        # Landscape downscale
        self.assertEqual(resize.calculate_crop_and_scale(3840, 2160, "r", 1080, "5"), (3840, 2160, 1920, 1080))
        self.assertEqual(resize.calculate_crop_and_scale(1920, 1080, "r", "720p", "5"), (1920, 1080, 1280, 720))
        self.assertEqual(resize.calculate_crop_and_scale(2560, 1080, "r", 720, "5"), (2560, 1080, 1707, 720))

        # Portrait downscale (short edge is width)
        self.assertEqual(resize.calculate_crop_and_scale(2160, 3840, "r", 1080, "5"), (2160, 3840, 1080, 1920))
        self.assertEqual(resize.calculate_crop_and_scale(1080, 1920, "r", "720p", "5"), (1080, 1920, 720, 1280))
        self.assertEqual(resize.calculate_crop_and_scale(900, 1200, "r", 720, "5"), (900, 1200, 720, 960))

        # Square downscale
        self.assertEqual(resize.calculate_crop_and_scale(2000, 2000, "r", 1080, "5"), (2000, 2000, 1080, 1080))
        self.assertEqual(resize.calculate_crop_and_scale(1000, 1000, "r", 720, "5"), (1000, 1000, 720, 720))

        # Cap-only default (keep_lower_resolution=True): files at or below target stay unchanged
        self.assertEqual(resize.calculate_crop_and_scale(640, 360, "r", 720, "5"), (640, 360, 640, 360))
        self.assertEqual(resize.calculate_crop_and_scale(1280, 720, "r", 720, "5"), (1280, 720, 1280, 720))
        self.assertEqual(resize.calculate_crop_and_scale(720, 1280, "r", 720, "5"), (720, 1280, 720, 1280))
        self.assertEqual(resize.calculate_crop_and_scale(500, 500, "r", 720, "5"), (500, 500, 500, 500))

        # Explicit upscale (keep_lower_resolution=False)
        self.assertEqual(
            resize.calculate_crop_and_scale(640, 360, "r", 720, "5", keep_lower_resolution=False),
            (640, 360, 1280, 720),
        )
        self.assertEqual(
            resize.calculate_crop_and_scale(360, 640, "r", 720, "5", keep_lower_resolution=False),
            (360, 640, 720, 1280),
        )

        # Aspect-ratio crop + short-edge resolution
        self.assertEqual(resize.calculate_crop_and_scale(3840, 2160, "r", 720, "9:16"), (1215, 2160, 720, 1280))
        self.assertEqual(resize.calculate_crop_and_scale(1920, 1080, "r", 720, "9:16"), (608, 1080, 608, 1080))
        # 1920x1080 cropped to 9:16 rounds width to 608, so 720 * (1080 / 608) = 1278.95 -> 1279 (1280 after video make_even)
        self.assertEqual(
            resize.calculate_crop_and_scale(1920, 1080, "r", 720, "9:16", keep_lower_resolution=False),
            (608, 1080, 720, 1279),
        )

    def test_resize_single_file_resolution_cap_and_portrait_ffmpeg(self):
        small_vid = self.dir_path / "small.mp4"
        small_vid.write_bytes(b"mp4")
        with patch("modules.resize.get_video_dimensions", return_value=(640, 360)), \
             patch("modules.resize.run_command") as mock_run:
            _, ok, status, _ = resize.resize_single_file(
                small_vid, method="r", scale_val=720, target_aspect="5", in_place_unchanged=True
            )
        self.assertTrue(ok)
        self.assertEqual(status, "UNCHANGED_SAME_FILE")
        mock_run.assert_not_called()

        portrait_vid = self.dir_path / "vertical.mp4"
        portrait_vid.write_bytes(b"mp4")
        with patch("modules.resize.get_video_dimensions", return_value=(1080, 1920)), \
             patch("modules.resize.get_video_encoder", return_value=("libx264", [], "")), \
             patch("modules.resize.run_command", return_value=(True, "")) as mock_run:
            _, ok, err, _ = resize.resize_single_file(
                portrait_vid, method="r", scale_val=720, target_aspect="5"
            )
        self.assertTrue(ok, err)
        cmd = mock_run.call_args[0][0]
        self.assertIn("scale=720:1280", cmd[cmd.index("-vf") + 1])


class TestResizeFPS(unittest.TestCase):
    def setUp(self):
        self.console = Console(force_terminal=False)

    def test_prompt_video_fps(self):
        with patch("customs.console.get_char", return_value="1"), \
             patch("customs.console.get_input", return_value=""):
            status, val = console_mod.prompt_video_fps()
            self.assertEqual(status, "success")
            self.assertIsNone(val)

        with patch("customs.console.get_char", return_value="2"):
            status, val = console_mod.prompt_video_fps()
            self.assertEqual(status, "success")
            self.assertEqual(val, 30)

        with patch("customs.console.get_char", return_value="3"):
            status, val = console_mod.prompt_video_fps()
            self.assertEqual(status, "success")
            self.assertEqual(val, 60)

        with patch("customs.console.get_char", return_value="4"), \
             patch("customs.console.get_input", return_value="24"):
            status, val = console_mod.prompt_video_fps()
            self.assertEqual(status, "success")
            self.assertEqual(val, 24.0)

        with patch("customs.console.get_char", return_value="4"), \
             patch("customs.console.get_input", return_value="nan"), \
             patch("time.sleep"):
            status, val = console_mod.prompt_video_fps()
            self.assertEqual(status, "invalid")
            self.assertIsNone(val)

        with patch("customs.console.get_char", return_value="b"):
            status, val = console_mod.prompt_video_fps()
            self.assertEqual(status, "back")

    def test_prompt_video_fps_cap_mode(self):
        out_single = StringIO()
        out_multi = StringIO()
        with patch("customs.console.console", Console(file=out_single, force_terminal=False)):
            status, val = console_mod.prompt_video_fps(
                get_char_func=lambda p="": "1",
                allow_default=True,
            )
            self.assertEqual((status, val), ("success", None))
        self.assertIn("Default FPS", out_single.getvalue())

        with patch("customs.console.console", Console(file=out_multi, force_terminal=False)):
            for key, expected in [("1", ("success", 30)), ("2", ("success", 60)), ("4", ("success", None)), ("b", ("back", None))]:
                res = console_mod.prompt_video_fps(
                    get_char_func=lambda p="", k=key: k,
                    allow_default=False,
                )
                self.assertEqual(res, expected)

            res_custom = console_mod.prompt_video_fps(
                get_char_func=lambda p="": "3",
                get_input_func=lambda p="": "25",
                allow_default=False,
            )
            self.assertEqual(res_custom, ("success", 25.0))

        multi_text = out_multi.getvalue()
        self.assertNotIn("Default FPS", multi_text)
        self.assertIn("4. Skip", multi_text)

    def test_should_convert_fps(self):
        self.assertFalse(resize.should_convert_fps(10.0, 30))
        self.assertFalse(resize.should_convert_fps(24.0, 30))
        self.assertFalse(resize.should_convert_fps(24000 / 1001, 30))
        self.assertFalse(resize.should_convert_fps(30000 / 1001, 30))
        self.assertFalse(resize.should_convert_fps(30.0, 30))
        self.assertTrue(resize.should_convert_fps(60.0, 30))
        self.assertTrue(resize.should_convert_fps(60000 / 1001, 30))
        self.assertTrue(resize.should_convert_fps(25.0, 24))
        self.assertFalse(resize.should_convert_fps(24000 / 1001, 24))
        self.assertTrue(resize.should_convert_fps(None, 30))
        self.assertFalse(resize.should_convert_fps(60.0, None))

        self.assertFalse(resize.should_convert_fps(30.0, 30, keep_lower_fps=False))
        self.assertFalse(resize.should_convert_fps(30000 / 1001, 30, keep_lower_fps=False))
        self.assertTrue(resize.should_convert_fps(24.0, 30, keep_lower_fps=False))
        self.assertTrue(resize.should_convert_fps(60.0, 30, keep_lower_fps=False))
        self.assertTrue(resize.should_convert_fps(30.0, 29.97, keep_lower_fps=False))
        self.assertFalse(resize.should_convert_fps(30000 / 1001, 29.97, keep_lower_fps=False))

    def test_parse_fps_and_probe_fallback(self):
        self.assertAlmostEqual(resize._parse_fps_value("30000/1001"), 30000 / 1001)
        self.assertEqual(resize._parse_fps_value("30/1"), 30.0)
        self.assertIsNone(resize._parse_fps_value("0/0"))
        self.assertIsNone(resize._parse_fps_value("nan"))
        self.assertIsNone(resize._parse_fps_value("-24"))

        fake_vfr = MagicMock()
        fake_vfr.stdout = json.dumps({
            "streams": [{"width": 1920, "height": 1080, "r_frame_rate": "600/1", "avg_frame_rate": "24/1"}]
        })
        with patch("shutil.which", return_value="/usr/bin/ffprobe"), \
             patch("subprocess.run", return_value=fake_vfr):
            w, h, fps = resize._probe_video_stream(Path("vfr.mp4"))
        self.assertEqual((w, h, fps), (1920, 1080, 24.0))

        fake_no_avg = MagicMock()
        fake_no_avg.stdout = json.dumps({
            "streams": [{"width": 1280, "height": 720, "r_frame_rate": "30/1", "avg_frame_rate": "0/0"}]
        })
        with patch("shutil.which", return_value="/usr/bin/ffprobe"), \
             patch("subprocess.run", return_value=fake_no_avg):
            w, h, fps = resize._probe_video_stream(Path("fallback.mp4"))
        self.assertEqual((w, h, fps), (1280, 720, 30.0))

    def test_resize_single_file_skips_ffmpeg_when_fps_unchanged(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vid = Path(tmpdir) / "clip30.mp4"
            vid.write_bytes(b"video")
            with patch("modules.resize._probe_video_stream", return_value=(1920, 1080, 30.0)), \
                 patch("modules.resize.run_command") as mock_run:
                _, ok, status, _ = resize.resize_single_file(
                    vid, method="4", scale_val=None, target_aspect="5",
                    fps=30, in_place_unchanged=True, keep_lower_fps=False,
                )
            self.assertTrue(ok)
            self.assertEqual(status, "UNCHANGED_SAME_FILE")
            mock_run.assert_not_called()

            with patch("modules.resize._probe_video_stream", return_value=(1920, 1080, 24.0)), \
                 patch("modules.resize.run_command") as mock_run:
                _, ok, status, _ = resize.resize_single_file(
                    vid, method="4", scale_val=None, target_aspect="5",
                    fps=30, in_place_unchanged=True, keep_lower_fps=True,
                )
            self.assertTrue(ok)
            self.assertEqual(status, "UNCHANGED_SAME_FILE")
            mock_run.assert_not_called()

    def test_resize_media_video_fps_flow(self):
        mock_conv = MagicMock()
        with tempfile.TemporaryDirectory() as tmpdir:
            img_file = Path(tmpdir) / "test.mp4"
            img_file.touch()

            char_inputs = ["1", "1", "2", "1"]
            text_inputs = ["50", ""]

            with patch("modules.resize.get_video_dimensions", return_value=(1920, 1080)), \
                 patch("modules.resize.resize_single_file", return_value=("test.mp4", True, "", 0.1)) as mock_resize, \
                 patch("customs.console.get_char", return_value="1"), \
                 patch("modules.resize.prompt_move_files"), \
                 patch("modules.resize.ensure_dependencies", return_value=True):
                resize.resize_media(
                    [str(img_file)], mock_conv, self.console,
                    get_char=lambda p: char_inputs.pop(0),
                    get_input=lambda p: text_inputs.pop(0),
                )
                self.assertEqual(mock_resize.call_args[1]["fps"], 30)
                self.assertTrue(mock_resize.call_args[1]["keep_lower_fps"])

    @unittest.skipUnless(bool(shutil.which("ffmpeg") and shutil.which("ffprobe")), "FFmpeg/ffprobe required")
    def test_resize_folder_mixed_fps_cap_at_30_real_ffmpeg(self):
        mock_conv = MagicMock()
        mock_conv.install_deps = False
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            v10 = _make_mp4(folder / "clip_10.mp4", fps=10)
            v24 = _make_mp4(folder / "clip_24.mp4", fps=24)
            v30 = _make_mp4(folder / "clip_30.mp4", fps=30)
            v60 = _make_mp4(folder / "clip_60.mp4", fps=60)

            out_io = StringIO()
            test_console = Console(file=out_io, force_terminal=False)
            chars = ["4", "5", "1", "2"]
            inputs = [""]

            with patch("modules.resize.ensure_dependencies", return_value=True), \
                 patch("customs.console.console", test_console), \
                 patch("customs.console.get_char", side_effect=lambda p="": chars.pop(0)), \
                 patch("modules.resize.prompt_move_files") as mock_move:
                ok = resize.resize_media(
                    [str(folder)],
                    mock_conv,
                    test_console,
                    get_char=lambda p="": chars.pop(0),
                    get_input=lambda p="": inputs.pop(0),
                )

            self.assertTrue(ok)
            self.assertNotIn("Default FPS", out_io.getvalue())
            self.assertFalse((folder / "clip_10_resized.mp4").exists())
            self.assertFalse((folder / "clip_24_resized.mp4").exists())
            self.assertFalse((folder / "clip_30_resized.mp4").exists())
            v60_out = folder / "clip_60_resized.mp4"
            self.assertTrue(v60_out.exists())
            self.assertAlmostEqual(resize.get_video_fps(v60_out), 30.0, delta=0.2)
            self.assertAlmostEqual(resize.get_video_fps(v10), 10.0, delta=0.2)
            self.assertAlmostEqual(resize.get_video_fps(v24), 24.0, delta=0.2)
            self.assertAlmostEqual(resize.get_video_fps(v30), 30.0, delta=0.2)

            mock_move.assert_called_once()
            self.assertEqual(mock_move.call_args[0][3], [v60_out])
            self.assertEqual(mock_move.call_args[1]["original_files"], [v60])
            self.assertIn("3 unchanged", out_io.getvalue())

    @unittest.skipUnless(bool(shutil.which("ffmpeg") and shutil.which("ffprobe")), "FFmpeg/ffprobe required")
    def test_resize_folder_multi_video_skip_fps_real_ffmpeg(self):
        mock_conv = MagicMock()
        mock_conv.install_deps = False
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            _make_mp4(folder / "clip_24.mp4", fps=24)
            _make_mp4(folder / "clip_60.mp4", fps=60)

            out_io = StringIO()
            test_console = Console(file=out_io, force_terminal=False)
            chars = ["4", "5", "4", "2", " "]
            inputs = [""]

            with patch("modules.resize.ensure_dependencies", return_value=True), \
                 patch("customs.console.console", test_console), \
                 patch("customs.console.get_char", side_effect=lambda p="": chars.pop(0)), \
                 patch("modules.resize.prompt_move_files") as mock_move:
                ok = resize.resize_media(
                    [str(folder)],
                    mock_conv,
                    test_console,
                    get_char=lambda p="": chars.pop(0),
                    get_input=lambda p="": inputs.pop(0),
                )

            self.assertTrue(ok)
            self.assertNotIn("Default FPS", out_io.getvalue())
            self.assertFalse((folder / "clip_24_resized.mp4").exists())
            self.assertFalse((folder / "clip_60_resized.mp4").exists())
            mock_move.assert_not_called()
            self.assertIn("2 unchanged", out_io.getvalue())

    @unittest.skipUnless(bool(shutil.which("ffmpeg") and shutil.which("ffprobe")), "FFmpeg/ffprobe required")
    def test_resize_folder_cap_fps_with_scale_preserves_lower_fps_real_ffmpeg(self):
        mock_conv = MagicMock()
        mock_conv.install_deps = False
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            _make_mp4(folder / "clip_10.mp4", width=320, height=240, fps=10)
            _make_mp4(folder / "clip_24.mp4", width=320, height=240, fps=24)
            _make_mp4(folder / "clip_30.mp4", width=320, height=240, fps=30)
            _make_mp4(folder / "clip_60.mp4", width=320, height=240, fps=60)

            out_io = StringIO()
            test_console = Console(file=out_io, force_terminal=False)
            chars = ["2", "7", "5", "1", "2"]
            inputs = ["120p", ""]

            with patch("modules.resize.ensure_dependencies", return_value=True), \
                 patch("customs.console.console", test_console), \
                 patch("customs.console.get_char", side_effect=lambda p="": chars.pop(0)), \
                 patch("modules.resize.prompt_move_files"):
                ok = resize.resize_media(
                    [str(folder)],
                    mock_conv,
                    test_console,
                    get_char=lambda p="": chars.pop(0),
                    get_input=lambda p="": inputs.pop(0),
                )

            self.assertTrue(ok)
            for name, expected_fps in [
                ("clip_10_resized.mp4", 10.0),
                ("clip_24_resized.mp4", 24.0),
                ("clip_30_resized.mp4", 30.0),
                ("clip_60_resized.mp4", 30.0),
            ]:
                out_f = folder / name
                self.assertTrue(out_f.exists(), f"Missing {name}")
                self.assertEqual(resize.get_video_dimensions(out_f), (160, 120))
                self.assertAlmostEqual(resize.get_video_fps(out_f), expected_fps, delta=0.2)

    @unittest.skipUnless(bool(shutil.which("ffmpeg") and shutil.which("ffprobe")), "FFmpeg/ffprobe required")
    def test_resize_folder_cap_fps_distinct_dest_copies_unchanged_real_ffmpeg(self):
        mock_conv = MagicMock()
        mock_conv.install_deps = False
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            src = root / "src"
            dest = root / "dest"
            src.mkdir()
            v24 = _make_mp4(src / "clip_24.mp4", fps=24)
            v30 = _make_mp4(src / "clip_30.mp4", fps=30)
            _make_mp4(src / "clip_60.mp4", fps=60)

            out_io = StringIO()
            test_console = Console(file=out_io, force_terminal=False)
            chars = ["4", "5", "1", "2"]
            inputs = [str(dest)]

            with patch("modules.resize.ensure_dependencies", return_value=True), \
                 patch("customs.console.console", test_console), \
                 patch("customs.console.get_char", side_effect=lambda p="": chars.pop(0)), \
                 patch("modules.resize.prompt_move_files"):
                ok = resize.resize_media(
                    [str(src)],
                    mock_conv,
                    test_console,
                    get_char=lambda p="": chars.pop(0),
                    get_input=lambda p="": inputs.pop(0),
                )

            self.assertTrue(ok)
            self.assertTrue((dest / "clip_24.mp4").exists())
            self.assertTrue((dest / "clip_30.mp4").exists())
            self.assertFalse((dest / "clip_24_resized.mp4").exists())
            self.assertFalse((dest / "clip_30_resized.mp4").exists())
            self.assertEqual((dest / "clip_24.mp4").read_bytes(), v24.read_bytes())
            self.assertEqual((dest / "clip_30.mp4").read_bytes(), v30.read_bytes())
            v60_out = dest / "clip_60_resized.mp4"
            self.assertTrue(v60_out.exists())
            self.assertAlmostEqual(resize.get_video_fps(v60_out), 30.0, delta=0.2)
            self.assertIn("2 unchanged", out_io.getvalue())


class TestResizePDF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.has_gs = bool(shutil.which("gs"))
        cls.has_magick = bool(shutil.which("magick"))

    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="conv_test_pdf_resize_"))

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _create_sample_pdf(self, filename="sample.pdf", w=600, h=800, pages=1):
        path = self.test_dir / filename
        cmd = [
            "gs",
            "-sDEVICE=pdfwrite",
            f"-dDEVICEWIDTHPOINTS={w}",
            f"-dDEVICEHEIGHTPOINTS={h}",
            f"-sOutputFile={path}",
            "-dBATCH",
            "-dNOPAUSE",
            "-c",
            " ".join(["showpage"] * pages),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return path

    def _create_image_pdf(self, filename="image_doc.pdf", img_w=2000, img_h=3000):
        if not self.has_magick:
            self.skipTest("ImageMagick required to create image PDF test asset")
        img_path = self.test_dir / "temp_scan.png"
        pdf_path = self.test_dir / filename
        subprocess.run(["magick", "-size", f"{img_w}x{img_h}", "plasma:fractal", str(img_path)], check=True, capture_output=True)
        subprocess.run(["magick", str(img_path), str(pdf_path)], check=True, capture_output=True)
        img_path.unlink(missing_ok=True)
        return pdf_path

    def test_get_pdf_dimensions(self):
        if not self.has_gs and not self.has_magick:
            self.skipTest("Neither gs nor magick available")
        pdf_path = self._create_sample_pdf("dim_test.pdf", w=612, h=792, pages=2)
        w, h = resize.get_pdf_dimensions(pdf_path)
        self.assertEqual((w, h), (612, 792))

        w2, h2 = resize.get_image_dimensions(pdf_path)
        self.assertEqual((w2, h2), (612, 792))

    def test_resize_pdf_by_percentage(self):
        if not self.has_gs:
            self.skipTest("Ghostscript required")
        pdf_path = self._create_sample_pdf("scale_pct.pdf", w=600, h=800)

        _, success, error, _ = resize.resize_single_file(
            pdf_path, method="1", scale_val=50.0, target_aspect="5"
        )
        self.assertTrue(success, f"Resize failed: {error}")
        out_file = self.test_dir / "scale_pct_resized.pdf"
        self.assertTrue(out_file.exists())

        out_w, out_h = resize.get_pdf_dimensions(out_file)
        self.assertEqual((out_w, out_h), (300, 400))

    def test_resize_pdf_by_target_height(self):
        if not self.has_gs:
            self.skipTest("Ghostscript required")
        pdf_path = self._create_sample_pdf("target_h.pdf", w=600, h=800)

        _, success, error, _ = resize.resize_single_file(
            pdf_path, method="2", scale_val=400, target_aspect="5"
        )
        self.assertTrue(success, f"Resize failed: {error}")
        out_file = self.test_dir / "target_h_resized.pdf"
        self.assertTrue(out_file.exists())

        out_w, out_h = resize.get_pdf_dimensions(out_file)
        self.assertEqual((out_w, out_h), (300, 400))

    def test_resize_pdf_by_exact_dimensions(self):
        if not self.has_gs:
            self.skipTest("Ghostscript required")
        pdf_path = self._create_sample_pdf("exact_dim.pdf", w=600, h=800)

        _, success, error, _ = resize.resize_single_file(
            pdf_path, method="3", scale_val=(500, 500), target_aspect="5"
        )
        self.assertTrue(success, f"Resize failed: {error}")
        out_file = self.test_dir / "exact_dim_resized.pdf"
        self.assertTrue(out_file.exists())

        out_w, out_h = resize.get_pdf_dimensions(out_file)
        self.assertEqual((out_w, out_h), (500, 500))

    def test_resize_multi_page_pdf(self):
        if not self.has_gs:
            self.skipTest("Ghostscript required")
        pdf_path = self._create_sample_pdf("multipage.pdf", w=600, h=800, pages=3)

        _, success, error, _ = resize.resize_single_file(
            pdf_path, method="1", scale_val=50.0, target_aspect="5"
        )
        self.assertTrue(success, f"Resize failed: {error}")
        out_file = self.test_dir / "multipage_resized.pdf"
        self.assertTrue(out_file.exists())

        count_cmd = [
            "gs", "-q", "-dNODISPLAY", "-dSAFER",
            f"--permit-file-read={out_file.resolve()}",
            "-c",
            f"({out_file.resolve()}) (r) file runpdfbegin pdfpagecount = quit",
        ]
        res = subprocess.run(count_cmd, capture_output=True, text=True, check=True)
        self.assertEqual(res.stdout.strip(), "3")

    def test_resize_image_based_pdf_downsampling(self):
        if not self.has_gs or not self.has_magick:
            self.skipTest("Ghostscript and ImageMagick required")

        img_pdf = self._create_image_pdf("scanned_photo.pdf", img_w=2000, img_h=3000)
        orig_size = img_pdf.stat().st_size
        self.assertGreater(orig_size, 100_000)

        _, success, error, _ = resize.resize_single_file(
            img_pdf, method="1", scale_val=50.0, target_aspect="5"
        )
        self.assertTrue(success, f"Resize failed: {error}")
        out_file = self.test_dir / "scanned_photo_resized.pdf"
        self.assertTrue(out_file.exists())

        resized_size = out_file.stat().st_size
        self.assertLess(resized_size, orig_size)

    def test_resize_pdf_strip_metadata(self):
        if not self.has_gs:
            self.skipTest("Ghostscript required")
        pdf_path = self._create_sample_pdf("metadata.pdf", w=600, h=800)

        _, success, error, _ = resize.resize_single_file(
            pdf_path, method="1", scale_val=50.0, target_aspect="5", strip_metadata=True
        )
        self.assertTrue(success, f"Resize failed: {error}")
        out_file = self.test_dir / "metadata_resized.pdf"
        self.assertTrue(out_file.exists())


class TestResizeInteractive(unittest.TestCase):
    def setUp(self):
        dep_patch = patch("modules.resize.ensure_dependencies", return_value=True)
        dep_patch.start()
        self.addCleanup(dep_patch.stop)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)
        self.conv = Converter()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_resize_media_strip_metadata_prompt(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        img_file = self.dir_path / "photo.png"
        img_file.touch()

        with patch.object(resize, "get_image_dimensions", return_value=(800, 600)), \
             patch.object(resize, "resize_single_file", return_value=("photo.png", True, "", 0.1)) as mock_resize, \
             patch("customs.console.console", test_console), \
             patch("customs.console.get_char", return_value="1"), \
             patch("modules.resize.prompt_move_files"):
            char_inputs = ["1", "5"]
            text_inputs = ["50", ""]
            resize.resize_media(
                [str(img_file)], self.conv, test_console,
                get_char=lambda p: char_inputs.pop(0),
                get_input=lambda p: text_inputs.pop(0),
            )

            mock_resize.assert_called_once()
            self.assertTrue(mock_resize.call_args[1].get("strip_metadata"))

        output = out_io.getvalue()
        self.assertIn("Strip metadata (EXIF/IPTC) for privacy?", output)
        self.assertNotIn("Confirm resizing of", output)

    def test_resize_media_dimensions_skips_aspect_ratio(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        img_file = self.dir_path / "photo2.png"
        img_file.touch()

        char_inputs = ["3"]
        text_inputs = ["800x600", ""]

        with patch.object(resize, "get_image_dimensions", return_value=(1920, 1080)), \
             patch.object(resize, "resize_single_file", return_value=("photo2.png", True, "", 0.1)) as mock_resize, \
             patch("customs.console.console", test_console), \
             patch("customs.console.get_char", return_value="1"), \
             patch("modules.resize.prompt_move_files"):
            resize.resize_media(
                [str(img_file)], self.conv, test_console,
                get_char=lambda p: char_inputs.pop(0),
                get_input=lambda p: text_inputs.pop(0),
            )

            mock_resize.assert_called_once()
            self.assertEqual(mock_resize.call_args[0][3], "5")

        output = out_io.getvalue()
        self.assertNotIn("Select Target Aspect Ratio:", output)

    def test_resize_back_navigation(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)
        img_file = self.dir_path / "back_test.png"
        img_file.touch()

        char_inputs = ["1", "b", "4", "1", "b", "2", "1"]
        text_inputs = ["50", ""]

        with patch.object(resize, "get_image_dimensions", return_value=(1920, 1080)), \
             patch.object(resize, "resize_single_file", return_value=("back_test.png", True, "", 0.1)) as mock_resize, \
             patch("customs.console.get_char", side_effect=lambda p="": char_inputs.pop(0)), \
             patch("modules.resize.prompt_move_files"):
            resize.resize_media(
                [str(img_file)], self.conv, test_console,
                get_char=lambda p: char_inputs.pop(0),
                get_input=lambda p: text_inputs.pop(0),
            )
            mock_resize.assert_called_once()
            self.assertEqual(mock_resize.call_args[0][3], "2")

    @unittest.skipUnless(bool(shutil.which("ffmpeg") and shutil.which("ffprobe")), "FFmpeg/ffprobe required")
    def test_resize_ignores_appledouble_and_resizes_ipad_aspect_to_16_9(self):
        src_dir = self.dir_path / "ipad_clips"
        src_dir.mkdir()
        _make_sample_mov(src_dir / "Local3.mov", width=320, height=240)
        apple_double = src_dir / "._Local3.mov"
        apple_double.write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00" + b"\x00" * 64)
        (src_dir / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")

        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        chars = ["4", "1", "1", "2"]
        inputs = [""]

        with patch("modules.resize.ensure_dependencies", return_value=True), \
             patch("customs.console.console", test_console), \
             patch("customs.console.get_char", side_effect=lambda p="": chars.pop(0)), \
             patch("modules.resize.prompt_move_files"):
            ok = resize.resize_media(
                [str(src_dir)],
                self.conv,
                test_console,
                get_char=lambda p="": chars.pop(0),
                get_input=lambda p="": inputs.pop(0),
            )

        self.assertTrue(ok)
        output_text = out_io.getvalue()
        self.assertNotIn("._Local3.mov", output_text)
        self.assertNotIn("Could not determine original dimensions", output_text)
        self.assertIn("1 resized, 0 failed", output_text.replace("✓ ", "").replace("✗ ", ""))

        resized_mov = src_dir / "Local3_resized.mov"
        self.assertTrue(resized_mov.exists())
        w, h = resize.get_video_dimensions(resized_mov)
        self.assertEqual((w, h), (320, 180))

        rot_mov = _make_sample_mov(self.dir_path / "portrait_rot.mov", width=320, height=240, rotate=90)
        w_orig, h_orig = resize.get_video_dimensions(rot_mov)
        self.assertEqual((w_orig, h_orig), (240, 320))
        _, rot_ok, rot_err, _ = resize.resize_single_file(rot_mov, method="4", scale_val=None, target_aspect="1")
        self.assertTrue(rot_ok, rot_err)
        rot_out = self.dir_path / "portrait_rot_resized.mov"
        self.assertTrue(rot_out.exists())
        w_out, h_out = resize.get_video_dimensions(rot_out)
        self.assertEqual((w_out, h_out), (240, 136))

    @unittest.skipUnless(bool(shutil.which("ffmpeg") and shutil.which("ffprobe")), "FFmpeg/ffprobe required")
    def test_resize_skip_scaling_and_aspect_allows_fps_and_metadata_strip(self):
        vid = _make_sample_mov(self.dir_path / "clip.mov", width=320, height=240, fps=60)
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        chars = ["4", "5", "2", "1"]
        inputs = [""]

        with patch("modules.resize.ensure_dependencies", return_value=True), \
             patch("customs.console.console", test_console), \
             patch("customs.console.get_char", side_effect=lambda p="": chars.pop(0)), \
             patch("modules.resize.prompt_move_files"):
            ok = resize.resize_media(
                [str(vid)],
                self.conv,
                test_console,
                get_char=lambda p="": chars.pop(0),
                get_input=lambda p="": inputs.pop(0),
            )

        self.assertTrue(ok)
        out_text = out_io.getvalue()
        self.assertNotIn("No changes selected", out_text)
        self.assertIn("Select FPS:", out_text)
        self.assertIn("Strip metadata (EXIF/IPTC) for privacy?", out_text)

        resized_vid = self.dir_path / "clip_resized.mov"
        self.assertTrue(resized_vid.exists())
        probe_fps = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=r_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1",
                str(resized_vid),
            ],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("30", probe_fps.stdout)
        probe_meta = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format_tags=comment",
                "-of", "default=noprint_wrappers=1:nokey=1", str(resized_vid),
            ],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(probe_meta.stdout.strip(), "")

    @unittest.skipUnless(bool(shutil.which("magick")), "ImageMagick required")
    def test_resize_no_actual_modifications_reports_done_same_file(self):
        img = _make_sample_png(self.dir_path / "photo.png", width=64, height=48)
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        chars = ["4", "5", "2", " "]
        inputs = [""]

        with patch("modules.resize.ensure_dependencies", return_value=True), \
             patch("customs.console.console", test_console), \
             patch("customs.console.get_char", side_effect=lambda p="": chars.pop(0)), \
             patch("modules.resize.prompt_move_files") as mock_post:
            ok = resize.resize_media(
                [str(img)],
                self.conv,
                test_console,
                get_char=lambda p="": chars.pop(0),
                get_input=lambda p="": inputs.pop(0),
            )

        self.assertTrue(ok)
        out_text = out_io.getvalue()
        self.assertIn("same file", out_text)
        self.assertIn("1 resized", out_text)
        self.assertFalse((self.dir_path / "photo_resized.png").exists())
        self.assertTrue(img.exists())
        mock_post.assert_not_called()

        dest_dir = self.dir_path / "copied_dest"
        chars2 = ["4", "5", "2"]
        inputs2 = [str(dest_dir)]
        with patch("modules.resize.ensure_dependencies", return_value=True), \
             patch("customs.console.console", test_console), \
             patch("customs.console.get_char", side_effect=lambda p="": chars2.pop(0)), \
             patch("modules.resize.prompt_move_files") as mock_post2:
            ok2 = resize.resize_media(
                [str(img)],
                self.conv,
                test_console,
                get_char=lambda p="": chars2.pop(0),
                get_input=lambda p="": inputs2.pop(0),
            )
        self.assertTrue(ok2)
        self.assertTrue((dest_dir / "photo.png").exists())
        mock_post2.assert_called_once()

    @unittest.skipUnless(bool(shutil.which("ffmpeg") and shutil.which("magick")), "FFmpeg and ImageMagick required")
    def test_resize_skip_scaling_and_aspect_image_strip_and_video_noop(self):
        img = self.dir_path / "with_exif.jpg"
        subprocess.run(
            ["magick", "-size", "64x48", "xc:red", "-set", "exif:ImageDescription", "SecretLocation", str(img)],
            check=True, capture_output=True,
        )
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)
        chars_img = ["4", "5", "1"]
        inputs_img = [""]
        with patch("modules.resize.ensure_dependencies", return_value=True), \
             patch("customs.console.console", test_console), \
             patch("customs.console.get_char", side_effect=lambda p="": chars_img.pop(0)), \
             patch("modules.resize.prompt_move_files"):
            ok_img = resize.resize_media(
                [str(img)], self.conv, test_console,
                get_char=lambda p="": chars_img.pop(0),
                get_input=lambda p="": inputs_img.pop(0),
            )
        self.assertTrue(ok_img)
        stripped_img = self.dir_path / "with_exif_resized.jpg"
        self.assertTrue(stripped_img.exists())
        exif_check = subprocess.run(
            ["magick", "identify", "-format", "%[exif:ImageDescription]", str(stripped_img)],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(exif_check.stdout.strip(), "")

        vid = _make_sample_mov(self.dir_path / "noop_vid.mov", width=320, height=180, fps=24)
        out_io2 = StringIO()
        test_console2 = Console(file=out_io2, force_terminal=False)
        chars_vid = ["4", "5", "1", "2", " "]
        inputs_vid = [""]
        with patch("modules.resize.ensure_dependencies", return_value=True), \
             patch("customs.console.console", test_console2), \
             patch("customs.console.get_char", side_effect=lambda p="": chars_vid.pop(0)), \
             patch("modules.resize.prompt_move_files") as mock_post:
            ok_vid = resize.resize_media(
                [str(vid)], self.conv, test_console2,
                get_char=lambda p="": chars_vid.pop(0),
                get_input=lambda p="": inputs_vid.pop(0),
            )
        self.assertTrue(ok_vid)
        self.assertIn("same file", out_io2.getvalue())
        self.assertFalse((self.dir_path / "noop_vid_resized.mov").exists())
        mock_post.assert_not_called()

    def test_prompt_resolution_presets_custom_and_back(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        for key, expected in [
            ("1", ("success", 2160)),
            ("2", ("success", 1440)),
            ("3", ("success", 1080)),
            ("4", ("success", 720)),
            ("5", ("success", 480)),
            ("6", ("success", 360)),
            ("b", ("back", None)),
        ]:
            res = console_mod.prompt_resolution(
                get_char_func=lambda p="", k=key: k,
                console_obj=test_console,
            )
            self.assertEqual(res, expected)

        for custom_text, expected in [
            ("144p", ("success", 144)),
            ("4K", ("success", 2160)),
            ("540", ("success", 540)),
        ]:
            res = console_mod.prompt_resolution(
                get_char_func=lambda p="": "7",
                get_input_func=lambda p="", t=custom_text: t,
                console_obj=test_console,
            )
            self.assertEqual(res, expected)

        with patch("time.sleep"):
            self.assertEqual(
                console_mod.prompt_resolution(
                    get_char_func=lambda p="": "7",
                    get_input_func=lambda p="": "not_a_res",
                    console_obj=test_console,
                ),
                ("invalid", None),
            )
            self.assertEqual(
                console_mod.prompt_resolution(
                    get_char_func=lambda p="": "9",
                    console_obj=test_console,
                ),
                ("invalid", None),
            )

        self.assertEqual(
            console_mod.prompt_resolution(
                get_char_func=lambda p="": "7",
                get_input_func=lambda p="": "",
                console_obj=test_console,
            ),
            ("invalid", None),
        )
        menu_text = out_io.getvalue()
        self.assertIn("4K (2160p)", menu_text)
        self.assertIn("1080p (Full HD)", menu_text)
        self.assertIn("720p (HD)", menu_text)
        self.assertIn("Custom", menu_text)

    def test_resize_media_resolution_menu_and_back_navigation(self):
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)
        img_file = self.dir_path / "photo_res.png"
        img_file.touch()

        # 2 (By Resolution) -> 3 (1080p) -> b (back to Resolution) -> b (back to Method)
        # -> 2 (By Resolution) -> 4 (720p) -> 5 (Skip aspect) -> 2 (No strip metadata)
        char_inputs = ["2", "3", "b", "b", "2", "4", "5", "2"]
        text_inputs = [""]

        with patch.object(resize, "get_image_dimensions", return_value=(1920, 1080)), \
             patch.object(resize, "resize_single_file", return_value=("photo_res.png", True, "", 0.1)) as mock_resize, \
             patch("customs.console.console", test_console), \
             patch("customs.console.get_char", side_effect=lambda p="": char_inputs.pop(0)), \
             patch("modules.resize.prompt_move_files"):
            resize.resize_media(
                [str(img_file)],
                self.conv,
                test_console,
                get_char=lambda p="": char_inputs.pop(0),
                get_input=lambda p="": text_inputs.pop(0),
            )

        mock_resize.assert_called_once()
        self.assertEqual(mock_resize.call_args[0][1], "r")
        self.assertEqual(mock_resize.call_args[0][2], 720)
        self.assertTrue(mock_resize.call_args[1]["keep_lower_resolution"])
        output = out_io.getvalue()
        self.assertIn("By Resolution (e.g., 720p, 1080p, 4K)", output)
        self.assertIn("Select Target Resolution:", output)

    @unittest.skipUnless(bool(shutil.which("ffmpeg") and shutil.which("ffprobe")), "FFmpeg/ffprobe required")
    def test_resize_media_mixed_orientations_and_cap_real_ffmpeg(self):
        folder = self.dir_path / "mixed_res"
        folder.mkdir()
        _make_mp4(folder / "landscape_540.mp4", width=960, height=540, fps=30)
        _make_mp4(folder / "portrait_540.mp4", width=540, height=960, fps=30)
        _make_mp4(folder / "small_180.mp4", width=320, height=180, fps=30)

        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)
        # 2 (By Resolution) -> 6 (360p) -> 5 (Skip aspect) -> 4 (Skip FPS, multi-video) -> 2 (No strip)
        chars = ["2", "6", "5", "4", "2"]
        inputs = [""]

        with patch("modules.resize.ensure_dependencies", return_value=True), \
             patch("customs.console.console", test_console), \
             patch("customs.console.get_char", side_effect=lambda p="": chars.pop(0)), \
             patch("modules.resize.prompt_move_files"):
            ok = resize.resize_media(
                [str(folder)],
                self.conv,
                test_console,
                get_char=lambda p="": chars.pop(0),
                get_input=lambda p="": inputs.pop(0),
            )

        self.assertTrue(ok)
        land_out = folder / "landscape_540_resized.mp4"
        port_out = folder / "portrait_540_resized.mp4"
        small_out = folder / "small_180_resized.mp4"
        self.assertTrue(land_out.exists())
        self.assertTrue(port_out.exists())
        self.assertFalse(small_out.exists())
        self.assertEqual(resize.get_video_dimensions(land_out), (640, 360))
        self.assertEqual(resize.get_video_dimensions(port_out), (360, 640))
        self.assertIn("1 unchanged", out_io.getvalue())


if __name__ == "__main__":
    unittest.main()
