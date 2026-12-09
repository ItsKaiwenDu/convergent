import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, mock_open, patch

from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import convergent
from convergent import Converter
from customs.file_process import get_convergent_tmp_dir
from customs.run_command import set_request_context
from modules import combine, compress, decompress, split


def _make_sample_pdf(path: Path, pages: int = 2) -> Path:
    subprocess.run(
        [
            "gs", "-sDEVICE=pdfwrite", "-dDEVICEWIDTHPOINTS=200", "-dDEVICEHEIGHTPOINTS=300",
            f"-sOutputFile={path}", "-dBATCH", "-dNOPAUSE",
            "-c", " ".join(["showpage"] * pages),
        ],
        check=True,
        capture_output=True,
    )
    return path


class TestCombine(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)
        self.conv = Converter()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_combine_rejects_input_as_output(self):
        pdf1 = self.dir_path / "a.pdf"
        pdf2 = self.dir_path / "b.pdf"
        pdf1.write_bytes(b"%PDF-1.4 a")
        pdf2.write_bytes(b"%PDF-1.4 b")

        res = combine.combine_pdfs([str(pdf1), str(pdf2)], output_path=str(pdf1), interactive=False)
        self.assertIsNone(res)
        self.assertIsNone(self.conv.combine_pdfs([str(pdf1), str(pdf2)], output_path=str(pdf1), interactive=False))

    def test_combine_videos_filter_complex_generation(self):
        vid1 = self.dir_path / "v1.mp4"
        vid2 = self.dir_path / "v2.mov"
        vid1.touch()
        vid2.touch()

        def fake_run_cmd(cmd):
            Path(cmd[-1]).touch()
            return True, ""

        with patch("modules.combine.run_command", side_effect=fake_run_cmd) as mock_cmd, \
             patch("modules.combine.has_audio_stream", side_effect=lambda p: str(p).endswith("v1.mp4")), \
             patch("modules.combine.get_media_duration", return_value=5.0):
            res = combine.combine_videos(
                [str(vid1), str(vid2)],
                output_path=str(self.dir_path / "out.mp4"),
                interactive=False,
            )
            self.assertIsNotNone(res)
            self.assertTrue(mock_cmd.called)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertIn("-filter_complex", cmd_args)
            filter_str = cmd_args[cmd_args.index("-filter_complex") + 1]
            self.assertIn("anullsrc=", filter_str)
            self.assertIn("concat=n=2:v=1:a=1", filter_str)

    def test_combine_videos_uses_hwaccel_with_software_fallback(self):
        vid1 = self.dir_path / "v1.mp4"
        vid2 = self.dir_path / "v2.mov"
        vid1.touch()
        vid2.touch()

        captured = []

        def fake_run_fallback(cmd):
            captured.append(cmd)
            if len(captured) == 1:
                return False, "hw fail"
            Path(cmd[-1]).touch()
            return True, ""

        with patch("modules.combine.get_video_encoder", return_value=("h264_videotoolbox", ["-allow_sw", "0", "-q:v", "65", "-pix_fmt", "yuv420p"], "vt")), \
             patch("modules.combine.run_command", side_effect=fake_run_fallback), \
             patch("modules.combine.has_audio_stream", return_value=False):
            res = combine.combine_videos(
                [str(vid1), str(vid2)],
                output_path=str(self.dir_path / "out.mp4"),
                interactive=False,
            )
        self.assertIsNotNone(res)
        self.assertEqual(len(captured), 2)
        hw_cmd, sw_cmd = captured
        self.assertIn("h264_videotoolbox", hw_cmd)
        self.assertNotIn("-hwaccel", hw_cmd)
        self.assertIn("libx264", sw_cmd)
        self.assertEqual(sw_cmd[sw_cmd.index("-preset") + 1], "fast")
        self.assertNotIn("-hwaccel", sw_cmd)

    def test_combine_videos_nvenc_omits_per_input_hwaccel_decode(self):
        vid1 = self.dir_path / "v1.mp4"
        vid2 = self.dir_path / "v2.mov"
        vid1.touch()
        vid2.touch()

        captured = []

        def fake_run(cmd):
            captured.append(cmd)
            Path(cmd[-1]).touch()
            return True, ""

        with patch("modules.combine.get_video_encoder", return_value=("h264_nvenc", ["-pix_fmt", "yuv420p"], "nvenc")), \
             patch("modules.combine.run_command", side_effect=fake_run), \
             patch("modules.combine.has_audio_stream", return_value=False):
            res = combine.combine_videos(
                [str(vid1), str(vid2)],
                output_path=str(self.dir_path / "out_nvenc.mp4"),
                interactive=False,
            )
        self.assertIsNotNone(res)
        self.assertEqual(len(captured), 1)
        nv_cmd = captured[0]
        self.assertIn("h264_nvenc", nv_cmd)
        self.assertNotIn("-hwaccel", nv_cmd)

    def test_same_extension_video_stream_incompatibility_checks(self):
        v1 = self.dir_path / "v1.mp4"
        v2 = self.dir_path / "v2.mp4"
        v1.touch()
        v2.touch()

        info1 = {"codec": "h264", "width": 1280, "height": 720, "fps": "24/1", "pix_fmt": "yuv420p", "has_audio": True}
        info2 = {"codec": "h264", "width": 640, "height": 480, "fps": "15/1", "pix_fmt": "yuv420p", "has_audio": True}
        info3 = {"codec": "h264", "width": 1280, "height": 720, "fps": "24/1", "pix_fmt": "yuv420p", "has_audio": False}

        with patch("modules.combine.get_video_stream_info", side_effect=[info1, info2]):
            self.assertFalse(combine.are_videos_stream_compatible([v1, v2]))

        with patch("modules.combine.get_video_stream_info", side_effect=[info1, info3]):
            self.assertFalse(combine.are_videos_stream_compatible([v1, v2]))

        with patch("modules.combine.get_video_stream_info", side_effect=[info1, info1]):
            self.assertTrue(combine.are_videos_stream_compatible([v1, v2]))

    def test_combine_gifs_uses_convergent_tmp_dir(self):
        g1 = self.dir_path / "a.gif"
        g2 = self.dir_path / "b.gif"
        g1.write_bytes(b"GIF89a")
        g2.write_bytes(b"GIF89a")
        out_gif = self.dir_path / "combined.gif"

        seen_concat_paths = []

        def fake_run_command(cmd):
            concat_arg = cmd[cmd.index("-i") + 1]
            seen_concat_paths.append(Path(concat_arg))
            Path(cmd[-1]).write_bytes(b"GIF89a")
            return True, ""

        with patch("modules.combine.run_command", side_effect=fake_run_command):
            res = combine.combine_gifs([str(g1), str(g2)], output_path=str(out_gif), interactive=False)

        self.assertEqual(res, out_gif)
        self.assertEqual(len(seen_concat_paths), 1)
        tmp_dir = get_convergent_tmp_dir().resolve()
        self.assertEqual(seen_concat_paths[0].parent.resolve(), tmp_dir)
        self.assertFalse(any(self.dir_path.glob("temp_ffmpeg_concat_*.txt")))

    def test_combine_single_file_rejects_wrong_extension(self):
        wrong = self.dir_path / "clip.mp4"
        wrong.write_bytes(b"ftyp")

        self.assertIsNone(combine.combine_pdfs([str(wrong)], interactive=False))
        self.assertIsNone(combine.combine_audios([str(wrong)], interactive=False))
        self.assertIsNone(combine.combine_gifs([str(wrong)], interactive=False))
        self.assertIsNone(combine.combine_txt([str(wrong)], interactive=False))

        not_video = self.dir_path / "doc.pdf"
        not_video.write_bytes(b"%PDF")
        self.assertIsNone(combine.combine_videos([str(not_video)], interactive=False))

    def test_video_metadata_newline(self):
        v = self.dir_path / "test.mp4"
        v.touch()

        output_io = StringIO()
        test_console = Console(file=output_io, force_terminal=False)

        with patch("modules.combine.console", test_console), \
             patch("modules.combine.get_media_duration", return_value=12.5), \
             patch("modules.combine.get_input", return_value="q"):
            combine.combine_videos([str(v)], interactive=True)

        self.assertIn("\nReading video metadata...", output_io.getvalue())

    def test_combine_videos_command_a_mixed_folder(self):
        init_v = self.dir_path / "initial.mp4"
        init_v.touch()

        folder = self.dir_path / "more_videos"
        folder.mkdir()
        v_mov = folder / "clip1.mov"
        v_mp4 = folder / "clip2.mp4"
        txt_file = folder / "notes.txt"
        v_mov.touch()
        v_mp4.touch()
        txt_file.touch()

        output_io = StringIO()
        test_console = Console(file=output_io, force_terminal=False)
        input_iter = iter(["a", "q"])

        with patch("modules.combine.console", test_console), \
             patch("modules.combine.get_media_duration", return_value=10.0), \
             patch("modules.combine.get_input", side_effect=lambda p="": next(input_iter)), \
             patch("modules.combine.prompt_paths", return_value=[str(folder)]):
            combine.combine_videos([str(init_v)], interactive=True)

        output = output_io.getvalue()
        self.assertIn("A.                Add more files", output)
        self.assertIn("clip1.mov", output)
        self.assertIn("clip2.mp4", output)
        self.assertIn("✓ Added 2 file(s).", output)
        self.assertNotIn("notes.txt", output)

    def test_combine_pdfs_command_a(self):
        p1 = self.dir_path / "doc1.pdf"
        p2 = self.dir_path / "doc2.pdf"
        p1.touch()
        p2.touch()

        output_io = StringIO()
        test_console = Console(file=output_io, force_terminal=False)
        input_iter = iter(["a", "q"])

        with patch("modules.combine.console", test_console), \
             patch("modules.combine.get_pdf_page_count", return_value=5), \
             patch("modules.combine.get_input", side_effect=lambda p="": next(input_iter)), \
             patch("modules.combine.prompt_paths", return_value=[str(p2)]):
            combine.combine_pdfs([str(p1)], interactive=True)

        output = output_io.getvalue()
        self.assertIn("A.                Add more files", output)
        self.assertIn("doc1.pdf", output)
        self.assertIn("doc2.pdf", output)
        self.assertIn("✓ Added 1 file(s).", output)

    def test_combine_txt_real(self):
        t1 = self.dir_path / "1.txt"
        t2 = self.dir_path / "2.txt"
        t1.write_text("Hello from file 1\n")
        t2.write_text("Hello from file 2\n")

        out_combined = self.dir_path / "merged.txt"
        res = self.conv.combine_txt([str(t1), str(t2)], output_path=str(out_combined), interactive=False)
        self.assertIsNotNone(res)
        self.assertTrue(out_combined.exists())
        content = out_combined.read_text()
        self.assertIn("Hello from file 1", content)
        self.assertIn("Hello from file 2", content)

    def test_combine_apostrophe_escaping(self):
        f1 = self.dir_path / "speaker's recording.wav"
        f1.touch()
        f2 = self.dir_path / "normal.wav"
        f2.touch()

        with patch("modules.combine.run_command", return_value=(True, "")), \
             patch("builtins.open", mock_open()) as mock_file:
            combine.combine_audios([str(f1), str(f2)], output_path=str(self.dir_path / "out.wav"), interactive=False)
            written_lines = [call[0][0] for call in mock_file().write.call_args_list if call[0]]
            escaped_found = any("'\\'''" in line or "\\'" in line for line in written_lines)
            self.assertTrue(escaped_found)

    def test_combine_mixed_audio_filter_complex(self):
        f1 = self.dir_path / "track1.wav"
        f1.touch()
        f2 = self.dir_path / "track2.flac"
        f2.touch()

        with patch("modules.combine.run_command", return_value=(True, "")) as mock_cmd:
            combine.combine_audios([str(f1), str(f2)], output_path=str(self.dir_path / "combined.mp3"), interactive=False)
            self.assertTrue(mock_cmd.called)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertIn("-filter_complex", cmd_args)
            self.assertIn("[0:a][1:a]concat=n=2:v=0:a=1[outa]", cmd_args)
            self.assertNotIn("-c", cmd_args)

    def test_pdf_page_count_falls_back_to_gs_without_mdls(self):
        pdf_file = self.dir_path / "dummy.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")

        fake_gs = MagicMock(returncode=0, stdout="5\n", stderr="")
        with patch("shutil.which", side_effect=lambda cmd: None if cmd == "mdls" else f"/usr/bin/{cmd}"), \
             patch("subprocess.run", return_value=fake_gs) as mock_run:
            self.assertEqual(split.get_pdf_page_count(str(pdf_file)), 5)
            self.assertEqual(combine.get_pdf_page_count(str(pdf_file)), 5)
            self.assertEqual(mock_run.call_count, 2)
            self.assertEqual(mock_run.call_args_list[0][0][0][0], "gs")
            self.assertEqual(mock_run.call_args_list[1][0][0][0], "gs")


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)
        self.conv = Converter()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_split_video_accurate_option(self):
        sample_vid = self.dir_path / "sample.mp4"
        sample_vid.touch()

        with patch("modules.split.get_media_duration", return_value=120.0), \
             patch("modules.split.run_command", return_value=(True, "")) as mock_cmd:
            split.split_video(sample_vid, mode="interval", interval=60, output_dir=self.dir_path / "split_fast", interactive=False)
            cmd_fast = mock_cmd.call_args[0][0]
            self.assertIn("-c", cmd_fast)
            self.assertEqual(cmd_fast[cmd_fast.index("-c") + 1], "copy")
            self.assertEqual(cmd_fast[cmd_fast.index("-f") + 1], "segment")
            self.assertEqual(cmd_fast[cmd_fast.index("-segment_time") + 1], "60.0")

            split.split_video(sample_vid, mode="parts", num_parts=3, output_dir=self.dir_path / "split_parts_fast", interactive=False)
            cmd_parts = mock_cmd.call_args[0][0]
            self.assertEqual(cmd_parts[cmd_parts.index("-f") + 1], "segment")
            self.assertEqual(cmd_parts[cmd_parts.index("-segment_times") + 1], "40,80")

            split.split_video(sample_vid, mode="interval", interval=60, output_dir=self.dir_path / "split_acc", interactive=False, accurate=True)
            cmd_acc = mock_cmd.call_args[0][0]
            self.assertNotIn("copy", cmd_acc)

    def test_split_video_accurate_uses_hwaccel_with_software_fallback(self):
        sample_vid = self.dir_path / "sample.mp4"
        sample_vid.touch()
        captured = []

        def fake_run(cmd):
            captured.append(cmd)
            if len(captured) == 1:
                return False, "hw fail"
            Path(cmd[-1]).touch()
            return True, ""

        with patch("modules.split.get_media_duration", return_value=30.0), \
             patch("modules.split.get_video_encoder", return_value=("h264_videotoolbox", ["-allow_sw", "0", "-q:v", "65", "-pix_fmt", "yuv420p"], "vt")), \
             patch("modules.split.run_command", side_effect=fake_run):
            out_dir = split.split_video(
                sample_vid, mode="interval", interval=60,
                output_dir=self.dir_path / "split_hw", interactive=False, accurate=True,
            )
        self.assertIsNotNone(out_dir)
        self.assertEqual(len(captured), 2)
        hw_cmd, sw_cmd = captured
        self.assertIn("h264_videotoolbox", hw_cmd)
        self.assertNotIn("-hwaccel", hw_cmd)
        self.assertIn("libx264", sw_cmd)
        self.assertEqual(sw_cmd[sw_cmd.index("-preset") + 1], "fast")
        self.assertNotIn("-hwaccel", sw_cmd)

    def test_split_loop_stops_subsequent_segments_on_cancellation(self):
        sample_vid = self.dir_path / "cancel_loop.mp4"
        sample_vid.touch()

        cancel_evt = threading.Event()
        set_request_context("test_cancel", cancel_evt)

        call_count = [0]

        def fake_run(cmd, cwd=None):
            call_count[0] += 1
            cancel_evt.set()
            return True, ""

        try:
            with patch("modules.split.get_media_duration", return_value=120.0), \
                 patch("modules.split.run_command", side_effect=fake_run):
                split.split_video(sample_vid, mode="parts", num_parts=5, output_dir=self.dir_path / "cancel_out", interactive=False)
            self.assertEqual(call_count[0], 1)

            call_count[0] = 0
            cancel_evt.clear()
            with patch("modules.split.get_media_duration", return_value=120.0), \
                 patch("modules.split.run_command", side_effect=fake_run):
                split.split_video(sample_vid, mode="parts", num_parts=5, output_dir=self.dir_path / "cancel_acc_out", interactive=False, accurate=True)
            self.assertEqual(call_count[0], 1)
        finally:
            set_request_context(None, None)

    @unittest.skipUnless(bool(shutil.which("ffmpeg")), "FFmpeg required")
    def test_split_video_and_audio_segment_muxer_real_ffmpeg(self):
        src_mp4 = self.dir_path / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "lavfi",
                "-i", "testsrc=size=160x120:rate=10:duration=4",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-y", str(src_mp4),
            ],
            check=True,
        )

        vid_interval_dir = self.dir_path / "vid_interval"
        vid_interval_dir.mkdir()
        sentinel = vid_interval_dir / "part_999.mp4"
        sentinel.write_bytes(b"existing-sentinel")

        res = split.split_video(src_mp4, mode="interval", interval=2, output_dir=vid_interval_dir, interactive=False)
        self.assertEqual(res, vid_interval_dir)
        self.assertTrue((vid_interval_dir / "part_001.mp4").exists())
        self.assertTrue((vid_interval_dir / "part_002.mp4").exists())
        self.assertEqual(sentinel.read_bytes(), b"existing-sentinel")
        generated_names = [Path(p).name for p in split.get_split_generated_files()]
        self.assertNotIn("part_999.mp4", generated_names)
        self.assertEqual(sorted(generated_names), ["part_001.mp4", "part_002.mp4"])

        vid_parts_dir = self.dir_path / "vid_parts"
        res_parts = split.split_video(src_mp4, mode="parts", num_parts=2, output_dir=vid_parts_dir, interactive=False)
        self.assertEqual(res_parts, vid_parts_dir)
        self.assertEqual(sorted(p.name for p in vid_parts_dir.glob("part_*.mp4")), ["part_001.mp4", "part_002.mp4"])

        src_mp3 = self.dir_path / "tone.mp3"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "lavfi",
                "-i", "sine=frequency=440:duration=4",
                "-c:a", "libmp3lame", "-y", str(src_mp3),
            ],
            check=True,
        )

        aud_interval_dir = self.dir_path / "aud_interval"
        res_aud = split.split_audio(src_mp3, mode="interval", interval=2, output_dir=aud_interval_dir, interactive=False)
        self.assertEqual(res_aud, aud_interval_dir)
        self.assertTrue((aud_interval_dir / "part_001.mp3").exists())
        self.assertTrue((aud_interval_dir / "part_002.mp3").exists())

        aud_parts_dir = self.dir_path / "aud_parts"
        res_aud_parts = split.split_audio(src_mp3, mode="parts", num_parts=2, output_dir=aud_parts_dir, interactive=False)
        self.assertEqual(res_aud_parts, aud_parts_dir)
        self.assertEqual(sorted(p.name for p in aud_parts_dir.glob("part_*.mp3")), ["part_001.mp3", "part_002.mp3"])

    def test_ghostscript_split_isolated_staging_preserves_existing_pages(self):
        pdf_file = self.dir_path / "doc2.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy pdf")

        split_out = self.dir_path / "split_dest"
        split_out.mkdir()
        sentinel_p3 = split_out / "page_003.pdf"
        sentinel_p3.write_text("sentinel page 3 content")

        def fake_gs_split(cmd, cwd=None):
            if cmd[0] == "gs":
                out_idx = cmd.index("-o") + 1
                pattern = cmd[out_idx]
                staging_p = Path(pattern).parent
                (staging_p / "page_001.pdf").write_bytes(b"%PDF-1.4 p1")
                (staging_p / "page_002.pdf").write_bytes(b"%PDF-1.4 p2")
                return True, ""
            return False, "unknown"

        with patch("modules.split.get_pdf_page_count", return_value=2), \
             patch("modules.split.run_command", side_effect=fake_gs_split):
            res_dir = split.split_pdf(str(pdf_file), mode="pages", output_dir=str(split_out), interactive=False)
            self.assertIsNotNone(res_dir)
            self.assertTrue((split_out / "page_001.pdf").exists())
            self.assertTrue((split_out / "page_002.pdf").exists())
            self.assertTrue(sentinel_p3.exists())
            self.assertEqual(sentinel_p3.read_text(), "sentinel page 3 content")

    def test_split_gif_invalid_choice_no_name_error(self):
        gif_path = self.dir_path / "anim.gif"
        gif_path.write_bytes(b"GIF89a")

        with patch("modules.split.get_media_duration", return_value=2.0), \
             patch("modules.split.get_char", side_effect=["x", "2", "z", "b"]), \
             patch("modules.split.time.sleep") as mock_sleep:
            res = split.split_gif(str(gif_path), interactive=True)

        self.assertIsNone(res)
        self.assertEqual(mock_sleep.call_count, 2)

    def test_split_pdf_custom_output_dir_never_trashed(self):
        custom_dir = self.dir_path / "my_custom_split_dir"
        custom_dir.mkdir()
        canary = custom_dir / "canary.txt"
        canary.write_text("preserve me")

        with patch("modules.split.send_to_trash") as mock_trash, \
             patch("modules.split.get_pdf_page_count", return_value=0):
            split.split_pdf("dummy.pdf", output_dir=str(custom_dir), interactive=False)
            for call_args in mock_trash.call_args_list:
                self.assertNotEqual(Path(call_args[0][0]).resolve(), custom_dir.resolve())
        self.assertTrue(canary.exists())

    @unittest.skipUnless(bool(shutil.which("gs")), "Ghostscript required")
    def test_split_to_custom_destination_real_pdf(self):
        pdf_file = _make_sample_pdf(self.dir_path / "book.pdf", pages=2)
        split_dest = self.dir_path / "split_out"
        out_io = StringIO()
        test_console = Console(file=out_io, force_terminal=False)

        with patch("convergent.ensure_dependencies", return_value=True), \
             patch("convergent.prompt_move_files"), \
             patch("convergent.flush_stdin"), \
             patch("modules.split.console", test_console), \
             patch("modules.split.get_char", return_value="1"):
            ok = convergent.handle_split(
                self.conv, [str(pdf_file)], test_console,
                get_char=lambda p="": "1",
                get_input=lambda p="": str(split_dest),
            )

        self.assertTrue(ok)
        self.assertTrue((split_dest / "page_001.pdf").exists())
        self.assertTrue((split_dest / "page_002.pdf").exists())


class TestCompressAndDecompress(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_compress_7z_password_parameter_no_dash(self):
        f = self.dir_path / "doc.txt"
        f.write_text("data")

        def fake_run(cmd, cwd=None):
            tmp_candidates = [a for a in cmd if ".tmp_" in a or a.endswith(".7z")]
            if tmp_candidates:
                Path(tmp_candidates[0]).touch()
            return True, ""

        with patch("modules.compress.shutil.which", return_value="/usr/local/bin/7z"), \
             patch("modules.compress.run_command", side_effect=fake_run) as mock_cmd:
            success, _, _ = compress.compress([f], "test.7z", "7Z", output_dir=self.dir_path)
            self.assertTrue(success)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertNotIn("-p-", cmd_args)

            success2, _, _ = compress.compress([f], "test.7z", "7Z", password="secret", output_dir=self.dir_path)
            self.assertTrue(success2)
            cmd_args2 = mock_cmd.call_args[0][0]
            self.assertIn("-psecret", cmd_args2)

    def test_archiver_path_injection_and_output_in_source_rejection(self):
        src_folder = self.dir_path / "my_source_folder"
        src_folder.mkdir()
        (src_folder / "file.txt").touch()

        nested_out = src_folder / "backup.zip"
        ok, err, _ = compress.compress([str(src_folder)], output_name=str(nested_out), format_choice="ZIP")
        self.assertFalse(ok)
        self.assertIn("cannot be placed inside source directory", err)

        hyphen_f = src_folder / "-flag.txt"
        hyphen_f.touch()
        at_f = src_folder / "@list.txt"
        at_f.touch()
        out_zip = self.dir_path / "clean.zip"

        def fake_compress_cmd(cmd, **kwargs):
            for a in cmd:
                if ".tmp_" in a:
                    Path(a).touch()
            return True, ""

        with patch("modules.compress.run_command", side_effect=fake_compress_cmd) as mock_cmd, \
             patch("shutil.move"):
            ok, _, _ = compress.compress([str(hyphen_f), str(at_f)], output_name=str(out_zip), format_choice="ZIP")
            self.assertTrue(ok)
            cmd_args = mock_cmd.call_args[0][0]
            rel_files = [a for a in cmd_args if a.endswith("-flag.txt") or a.endswith("@list.txt")]
            self.assertTrue(all(a.startswith("./") for a in rel_files))

    def test_7z_compression_preserves_subfolder_paths(self):
        d1 = self.dir_path / "sub_a"
        d2 = self.dir_path / "sub_b"
        d1.mkdir()
        d2.mkdir()
        f1 = d1 / "report.txt"
        f2 = d2 / "report.txt"
        f1.write_text("report A")
        f2.write_text("report B")

        with patch("modules.compress.shutil.which", return_value="/usr/local/bin/7z"), \
             patch("modules.compress.run_command", return_value=(True, "")) as mock_cmd:
            compress.compress([f1, f2], output_name="out.7z", format_choice="7Z", output_dir=self.dir_path)
            self.assertTrue(mock_cmd.called)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertIn("-spf", cmd_args)

    def test_decompress_password_support(self):
        dummy_zip = self.dir_path / "secure.zip"
        dummy_zip.touch()

        with patch("shutil.which", return_value="/usr/bin/unzip"), \
             patch("modules.decompress.run_command", return_value=(True, "")) as mock_cmd:
            success, _, _ = decompress.decompress(dummy_zip, output_dir=self.dir_path / "out", password="my_password")
            self.assertTrue(success)
            cmd_args = mock_cmd.call_args[0][0]
            self.assertIn("-P", cmd_args)
            self.assertEqual(cmd_args[cmd_args.index("-P") + 1], "my_password")

    def test_decompress_tar_zst_and_list_members(self):
        archive = self.dir_path / "bundle.tar.zst"
        archive.write_bytes(b"zstd-fake")
        out_dir = self.dir_path / "out"

        with patch("shutil.which", return_value="/usr/bin/tar"), \
             patch("modules.decompress.run_command", return_value=(True, "")) as mock_cmd:
            ok, err, res_dir = decompress.decompress(archive, output_dir=out_dir)

        self.assertTrue(ok)
        self.assertEqual(err, "")
        self.assertEqual(res_dir, out_dir.resolve())
        cmd = mock_cmd.call_args[0][0]
        self.assertEqual(cmd[:3], ["tar", "--zstd", "-xf"])

        with patch("tarfile.open", side_effect=RuntimeError("no zstd")), \
             patch("shutil.which", return_value="/usr/bin/tar"), \
             patch("modules.decompress.run_command_output", return_value=(0, "dir/\ndir/file.txt\n", "")):
            members = decompress.list_archive_members(archive)

        self.assertEqual(members, [("dir", True), ("dir/file.txt", False)])

    def test_decompress_archive_stem_compound_suffixes(self):
        self.assertEqual(decompress.archive_stem(Path("out.tar.gz")), "out")
        self.assertEqual(decompress.archive_stem(Path("out.tar.bz2")), "out")
        self.assertEqual(decompress.archive_stem(Path("out.TAR.XZ")), "out")
        self.assertEqual(decompress.archive_stem(Path("out.tar.zst")), "out")
        self.assertEqual(decompress.archive_stem(Path("out.zip")), "out")

    def test_decompress_7z_and_unrar_member_parsers(self):
        parsed_7z = decompress._parse_7z_slt_members(
            "Listing archive: test.7z\n----------\nPath = sub\nAttributes = D drwxr-xr-x\n\nPath = sub/b.txt\nAttributes = A\n"
        )
        self.assertEqual(parsed_7z, [("sub", True), ("sub/b.txt", False)])

        parsed_rar = decompress._parse_unrar_lt_members(
            "        Name: sub\n        Type: Directory\n        Name: sub/b.txt\n        Type: File\n"
        )
        self.assertEqual(parsed_rar, [("sub", True), ("sub/b.txt", False)])


if __name__ == "__main__":
    unittest.main()
