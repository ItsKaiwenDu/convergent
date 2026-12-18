import concurrent.futures
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from customs.cache import CacheManager, get_file_fingerprint
from customs.file_process import get_convergent_tmp_dir, prompt_move_files
from customs.hwaccel import get_video_encoder
from customs.run_command import (
    CURRENT_CHILD_THREADS,
    apply_ffmpeg_thread_limit,
    clear_which_cache,
    compute_child_thread_limit,
    run_command,
    send_many_to_trash,
    which_cached,
)
from modules import audio as audio_mod
from modules import combine as combine_mod
from modules import ocr as ocr_mod
from modules import resize as resize_mod
from modules import split as split_mod
from modules import stt as stt_mod
from modules import video as video_mod


def _make_test_console():
    return Console(file=StringIO(), force_terminal=False)


class TestThreadOversubscriptionFix(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_compute_child_thread_limit(self):
        self.assertIsNone(compute_child_thread_limit(0))
        self.assertIsNone(compute_child_thread_limit(1))
        with patch("os.cpu_count", return_value=8):
            self.assertEqual(compute_child_thread_limit(2), 4)
            self.assertEqual(compute_child_thread_limit(4), 2)
            self.assertEqual(compute_child_thread_limit(16), 1)

    def test_execute_subprocess_injects_thread_env_for_magick_and_tesseract(self):
        captured_envs = []

        def fake_popen(cmd, **kwargs):
            captured_envs.append((cmd[0], kwargs.get("env")))
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate.return_value = ("", "")
            return proc

        tok = CURRENT_CHILD_THREADS.set(2)
        try:
            with patch("customs.run_command.subprocess.Popen", side_effect=fake_popen):
                # ImageMagick gets MAGICK_THREAD_LIMIT
                run_command(["magick", "a.png", "b.jpg"])
                # Explicit env value is respected
                run_command(["convert", "a.png", "b.jpg"], env={"MAGICK_THREAD_LIMIT": "6"})
                # Tesseract gets OMP_THREAD_LIMIT
                run_command(["tesseract", "a.png", "stdout"])
                # Unrelated binary does not get mutated env
                run_command(["echo", "hi"])
        finally:
            CURRENT_CHILD_THREADS.reset(tok)

        self.assertEqual(captured_envs[0][1]["MAGICK_THREAD_LIMIT"], "2")
        self.assertEqual(captured_envs[1][1]["MAGICK_THREAD_LIMIT"], "6")
        self.assertEqual(captured_envs[2][1]["OMP_THREAD_LIMIT"], "2")
        self.assertIsNone(captured_envs[3][1])

    def test_ffmpeg_and_whisper_receive_thread_limit_only_when_set(self):
        base_cmd = ["ffmpeg", "-i", "in.mp4", "-y", "-loglevel", "error", "-c:v", "libx264", "out.mp4"]
        # Single-file default (None): unchanged
        self.assertEqual(apply_ffmpeg_thread_limit(base_cmd), base_cmd)

        tok = CURRENT_CHILD_THREADS.set(3)
        try:
            limited = apply_ffmpeg_thread_limit(base_cmd)
            self.assertIn("-threads", limited)
            self.assertEqual(limited[limited.index("-threads") + 1], "3")
            # Already-specified -threads is preserved
            already = ["ffmpeg", "-i", "in.mp4", "-threads", "1", "-c:v", "libx264", "out.mp4"]
            self.assertEqual(apply_ffmpeg_thread_limit(already), already)

            # Whisper CLI gets -t 3 when CURRENT_CHILD_THREADS is set
            audio_f = self.dir_path / "clip.wav"
            audio_f.write_bytes(b"wav")
            captured_whisper = []

            def fake_whisper_run(cmd, **kwargs):
                captured_whisper.append(cmd)
                prefix = cmd[cmd.index("-of") + 1]
                Path(f"{prefix}.txt").write_text("hello", encoding="utf-8")
                return True, ""

            with patch("modules.stt.find_whisper_binary", return_value="/usr/local/bin/whisper-cli"), \
                 patch("modules.stt.extract_audio_for_stt", return_value=audio_f), \
                 patch("modules.stt.get_model_path", return_value=self.dir_path / "ggml-base.bin"), \
                 patch("modules.stt.run_command", side_effect=fake_whisper_run):
                ok, err = stt_mod.convert_audio_to_text(audio_f, "TXT")
            self.assertTrue(ok, err)
            self.assertIn("-t", captured_whisper[0])
            self.assertEqual(captured_whisper[0][captured_whisper[0].index("-t") + 1], "3")
        finally:
            CURRENT_CHILD_THREADS.reset(tok)

    def test_batch_process_sets_child_threads_in_workers_but_not_single_file(self):
        from convergent import Converter
        from customs import file_process

        conv = Converter()
        f1 = self.dir_path / "small.png"
        f2 = self.dir_path / "large.png"
        f1.write_bytes(b"1" * 10)
        f2.write_bytes(b"2" * 5000)

        seen_limits = []

        def fake_single(c, f, target_format, *args, **kwargs):
            seen_limits.append((f.name, CURRENT_CHILD_THREADS.get()))
            f.with_suffix(".jpg").write_bytes(b"jpg")
            return f.name, True, "", 0.01

        with patch.object(conv, "prepare_conversion", return_value=True), \
             patch("customs.file_process.process_single_file", side_effect=fake_single), \
             patch("os.cpu_count", return_value=8):
            file_process.process(
                conv, _make_test_console(), lambda p="": "y", ["PNG"], "JPG",
                [str(f1), str(f2)], jobs=2, overwrite=True, interactive=False, use_cache=False,
            )

        self.assertEqual(len(seen_limits), 2)
        self.assertTrue(all(limit == 4 for _, limit in seen_limits))
        # Parent thread context must remain untouched
        self.assertIsNone(CURRENT_CHILD_THREADS.get())

        # Single-file run must leave CURRENT_CHILD_THREADS as None
        seen_limits.clear()
        with patch.object(conv, "prepare_conversion", return_value=True), \
             patch("customs.file_process.process_single_file", side_effect=fake_single):
            file_process.process(
                conv, _make_test_console(), lambda p="": "y", ["PNG"], "JPG",
                [str(f1)], jobs=4, overwrite=True, interactive=False, use_cache=False,
            )
        self.assertEqual(seen_limits, [("small.png", None)])


class TestFastPathCacheAndBatchCommits(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)
        self.db_path = self.dir_path / "cache.sqlite"
        self.cache = CacheManager(db_path=self.db_path, ttl_days=30.0)

    def tearDown(self):
        self.cache.close()
        self.temp_dir.cleanup()

    def test_schema_v1_migration_to_v2(self):
        legacy_db = self.dir_path / "legacy_v1.sqlite"
        conn = sqlite3.connect(str(legacy_db))
        conn.executescript("""
            CREATE TABLE entries (
                key TEXT PRIMARY KEY, src_path TEXT, src_hash TEXT, src_mtime REAL,
                src_size INTEGER, out_path TEXT, out_mtime REAL, out_size INTEGER,
                out_hash TEXT, params_hash TEXT, created_at REAL, last_accessed_at REAL
            );
            PRAGMA user_version = 1;
        """)
        conn.commit()
        conn.close()

        mgr = CacheManager(db_path=legacy_db, ttl_days=30.0)
        try:
            ver = mgr.conn.execute("PRAGMA user_version;").fetchone()[0]
            self.assertEqual(ver, 2)
            cols = {row[1] for row in mgr.conn.execute("PRAGMA table_info(entries);").fetchall()}
            for col in ("src_mtime_ns", "src_ino", "out_mtime_ns", "out_ino"):
                self.assertIn(col, cols)
        finally:
            mgr.close()

    def test_racy_clean_fast_path_skips_rehash_for_old_files_and_hashes_for_recent_or_strict(self):
        src = self.dir_path / "old_src.png"
        out = self.dir_path / "old_src.jpg"
        src.write_bytes(b"source content bytes")
        out.write_bytes(b"output content bytes")

        # Backdate both files by 10 seconds so they are outside the 1.5s racy-clean window
        old_ts = time.time() - 10.0
        os.utime(src, (old_ts, old_ts))
        os.utime(out, (old_ts, old_ts))

        params = {"target": "JPG"}
        self.cache.save(src, out, params)

        with patch("customs.cache.get_file_fingerprint", side_effect=AssertionError("Should skip hashing on racy-clean hit")):
            is_valid, reason = self.cache.is_cached_valid(src, out, params)
        self.assertTrue(is_valid)
        self.assertTrue(reason.startswith("blake2b:"))

        # Strict mode forces re-hashing even for old files
        with patch.dict(os.environ, {"CONVERGENT_CACHE_STRICT": "1"}), \
             patch("customs.cache.get_file_fingerprint", wraps=get_file_fingerprint) as spy_fp:
            is_valid_strict, _ = self.cache.is_cached_valid(src, out, params)
        self.assertTrue(is_valid_strict)
        self.assertEqual(spy_fp.call_count, 2)

    def test_no_double_hash_on_invalidation_then_save(self):
        src = self.dir_path / "doc.txt"
        out = self.dir_path / "doc.pdf"
        src.write_bytes(b"version 1")
        out.write_bytes(b"pdf 1")
        params = {"target": "PDF"}
        self.cache.save(src, out, params)

        # Mutate src so is_cached_valid hashes it and returns hash mismatch
        src.write_bytes(b"version 2 mutated")
        with patch("customs.cache.get_file_fingerprint", wraps=get_file_fingerprint) as spy_fp:
            valid, reason = self.cache.is_cached_valid(src, out, params)
            self.assertFalse(valid)
            self.assertEqual(reason, "hash mismatch")
            # Now save after re-conversion: src must NOT be hashed a second time!
            out.write_bytes(b"pdf 2")
            self.cache.save(src, out, params)

        hashed_paths = [call.args[0] for call in spy_fp.call_args_list]
        self.assertEqual(hashed_paths.count(src), 1)

    def test_check_batch_and_deferred_commit_flush(self):
        params = {"target": "JPG"}
        pairs = []
        old_ts = time.time() - 10.0
        for i in range(12):
            src = self.dir_path / f"img_{i}.png"
            out = self.dir_path / f"img_{i}.jpg"
            src.write_bytes(f"src-{i}".encode())
            out.write_bytes(f"out-{i}".encode())
            os.utime(src, (old_ts, old_ts))
            os.utime(out, (old_ts, old_ts))
            pairs.append((src, out))
            if i < 10:
                self.cache.save(src, out, params, commit=False)
        self.cache.flush()

        # Verify persisted across a fresh connection
        fresh = CacheManager(db_path=self.db_path, ttl_days=30.0)
        try:
            with patch("customs.cache.get_file_fingerprint", side_effect=AssertionError("Fast path should avoid hashing hits")):
                results = fresh.check_batch(pairs, params)
            self.assertEqual(len(results), 12)
            for i, (src, out, valid, reason) in enumerate(results):
                if i < 10:
                    self.assertTrue(valid, f"Entry {i} should hit")
                    self.assertTrue(reason.startswith("blake2b:"))
                else:
                    self.assertFalse(valid)
                    self.assertEqual(reason, "miss")
        finally:
            fresh.close()


class TestLazyImportsWhichTmpAndTrash(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        clear_which_cache()
        self.temp_dir.cleanup()

    def test_convergent_lazy_loads_heavy_modules_in_fresh_python(self):
        code = (
            "import sys, convergent; "
            "eager = [m for m in ('modules.ocr','modules.stt','modules.video','modules.combine','modules.split') if m in sys.modules]; "
            "assert not eager, f'Eagerly imported: {eager}'; "
            "mod = convergent.video; "
            "assert 'modules.video' in sys.modules and hasattr(mod, 'convert_video'); "
            "print('OK')"
        )
        res = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT), capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("OK", res.stdout)

    def test_which_cached_caches_real_calls_and_bypasses_mocks(self):
        clear_which_cache()
        first = which_cached("python3", shutil.which)
        second = which_cached("python3", shutil.which)
        self.assertEqual(first, second)

        with patch("shutil.which", return_value="/mock/bin/tool"):
            self.assertEqual(which_cached("python3", shutil.which), "/mock/bin/tool")

    def test_get_convergent_tmp_dir_caches_per_home(self):
        fake_home = self.dir_path / "fake_home"
        fake_home.mkdir()
        with patch("pathlib.Path.home", return_value=fake_home):
            d1 = get_convergent_tmp_dir()
            with patch.object(Path, "touch", side_effect=AssertionError("Should not re-probe cached tmp dir")):
                d2 = get_convergent_tmp_dir()
        self.assertEqual(d1, d2)

    def test_send_many_to_trash_batches_into_single_call(self):
        files = []
        for i in range(4):
            p = self.dir_path / f"f_{i}.txt"
            p.write_text("x", encoding="utf-8")
            files.append(p)

        fake_run = MagicMock(return_value=MagicMock(returncode=0))
        with patch("customs.run_command.sys.platform", "darwin"), \
             patch("customs.run_command.which_cached", return_value="/usr/bin/trash"), \
             patch("customs.run_command.subprocess.run", fake_run):
            res = send_many_to_trash(files)

        self.assertEqual(fake_run.call_count, 1)
        cmd = fake_run.call_args[0][0]
        self.assertEqual(cmd[0], "trash")
        self.assertEqual(len(cmd), 5)
        self.assertTrue(all(res.values()))

        # Verify prompt_move_files uses send_many_to_trash for multi-file undo
        with patch("customs.file_process.send_many_to_trash", return_value={p: True for p in files}) as mock_batch:
            prompt_move_files(_make_test_console(), lambda p="": "u", lambda p="": "", files)
        mock_batch.assert_called_once()


class TestParallelOcrSplitCombineAndScheduling(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_parallel_multipage_pdf_ocr_preserves_page_order(self):
        pdf = self.dir_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        tmp_pages_dir = self.dir_path / "pages"
        tmp_pages_dir.mkdir()
        pages = []
        for i in range(4):
            p = tmp_pages_dir / f"page_{i+1:03d}.png"
            p.write_bytes(b"png")
            pages.append(p)

        def slow_tesseract(img_path: Path):
            # Reverse sleep so later pages finish earlier — verifies order preservation
            idx = int(img_path.stem.split("_")[1])
            time.sleep((5 - idx) * 0.01)
            return f"PAGE-{idx}"

        with patch("modules.ocr.HAS_MACOS_VISION", False), \
             patch("modules.ocr._convert_pdf_to_temp_images", return_value=(tmp_pages_dir, pages)), \
             patch("modules.ocr._ocr_tesseract", side_effect=slow_tesseract):
            ok, err = ocr_mod.convert_image_to_text(pdf, "TXT")

        self.assertTrue(ok, err)
        self.assertEqual(pdf.with_suffix(".txt").read_text(encoding="utf-8"), "PAGE-1\n\nPAGE-2\n\nPAGE-3\n\nPAGE-4")

    def test_parallel_split_pdf_ranges_deterministic_order(self):
        pdf = self.dir_path / "book.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        out_dir = self.dir_path / "out_split"

        def fake_gs(cmd):
            out_path = Path(cmd[cmd.index("-o") + 1])
            # Vary timing to force out-of-order thread completion
            if "part_1_" in out_path.name:
                time.sleep(0.03)
            out_path.write_bytes(b"%PDF-1.4 part")
            return True, ""

        with patch("modules.split.get_pdf_page_count", return_value=10), \
             patch("modules.split.run_command", side_effect=fake_gs):
            res = split_mod.split_pdf(str(pdf), mode="ranges", ranges="1-3,4-6,7-10", output_dir=str(out_dir), interactive=False)

        self.assertEqual(res, out_dir)
        generated = [Path(p).name for p in split_mod.get_split_generated_files()]
        self.assertEqual(generated, ["part_1_1-3.pdf", "part_2_4-6.pdf", "part_3_7-10.pdf"])

        # Parallel GIF interval split preserves deterministic part order
        gif = self.dir_path / "anim.gif"
        gif.write_bytes(b"GIF89a")
        gif_out = self.dir_path / "gif_split"

        def fake_gif_ff(cmd):
            out_path = Path(cmd[-1])
            if out_path.name == "part_001.gif":
                time.sleep(0.03)
            out_path.write_bytes(b"GIF89a")
            return True, ""

        with patch("modules.split.get_media_duration", return_value=15.0), \
             patch("modules.split.run_command", side_effect=fake_gif_ff):
            res_gif = split_mod.split_gif(str(gif), mode="interval", interval=5.0, output_dir=str(gif_out), interactive=False)
        self.assertEqual(res_gif, gif_out)
        self.assertEqual(
            [Path(p).name for p in split_mod.get_split_generated_files()],
            ["part_001.gif", "part_002.gif", "part_003.gif"],
        )

    def test_combine_single_call_video_probe_and_parallel_office(self):
        vid = self.dir_path / "v.mp4"
        vid.write_bytes(b"mp4")
        fake_json = json.dumps({
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080, "r_frame_rate": "30/1", "pix_fmt": "yuv420p"},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
            "format": {"duration": "12.5"},
        })
        with patch("modules.combine.subprocess.run", return_value=MagicMock(returncode=0, stdout=fake_json)) as mock_run:
            info = combine_mod.get_video_stream_info(vid)

        self.assertEqual(mock_run.call_count, 1)
        self.assertEqual(info["codec"], "h264")
        self.assertEqual(info["width"], "1920")
        self.assertEqual(info["height"], "1080")
        self.assertTrue(info["has_audio"])
        self.assertAlmostEqual(info["duration"], 12.5)

        # Parallel combine_office preserves order
        d1 = self.dir_path / "01.docx"
        d2 = self.dir_path / "02.docx"
        d3 = self.dir_path / "03.docx"
        for d in (d1, d2, d3):
            d.write_bytes(b"docx")

        def fake_convert_office(temp_office: Path, target_ext: str):
            if temp_office.stem.endswith("_1"):
                time.sleep(0.03)
            temp_office.with_suffix(".pdf").write_bytes(b"%PDF")
            return True, ""

        gs_cmds = []

        def fake_gs_merge(cmd):
            gs_cmds.append(cmd)
            out_flag = next(a for a in cmd if a.startswith("-sOUTPUTFILE="))
            Path(out_flag.split("=", 1)[1]).write_bytes(b"%PDF merged")
            return True, ""

        with patch("modules.doc.convert_office", side_effect=fake_convert_office), \
             patch("modules.combine.run_command", side_effect=fake_gs_merge):
            out_pdf = combine_mod.combine_office(
                [str(d1), str(d2), str(d3)], "docx",
                output_path=str(self.dir_path / "merged.pdf"), interactive=False,
            )

        self.assertIsNotNone(out_pdf)
        self.assertTrue(out_pdf.exists())
        merged_inputs = gs_cmds[0][-3:]
        self.assertTrue(merged_inputs[0].endswith("_1.pdf"))
        self.assertTrue(merged_inputs[1].endswith("_2.pdf"))
        self.assertTrue(merged_inputs[2].endswith("_3.pdf"))

    def test_largest_first_scheduling_and_non_rich_parallel_pool(self):
        from convergent import Converter
        from customs import file_process

        conv = Converter()
        tiny = self.dir_path / "a_tiny.png"
        med = self.dir_path / "b_med.png"
        huge = self.dir_path / "c_huge.png"
        tiny.write_bytes(b"x" * 10)
        med.write_bytes(b"x" * 1000)
        huge.write_bytes(b"x" * 50000)

        submitted_order = []
        thread_ids = set()

        def fake_single(c, f, target_format, *args, **kwargs):
            submitted_order.append(f.name)
            thread_ids.add(threading.get_ident())
            time.sleep(0.02)
            f.with_suffix(".jpg").write_bytes(b"jpg")
            return f.name, True, "", 0.02

        # jobs=1 confirms exact largest-first submission order; HAS_RICH=False still uses ThreadPoolExecutor
        with patch("customs.file_process.HAS_RICH", False), \
             patch.object(conv, "prepare_conversion", return_value=True), \
             patch("customs.file_process.process_single_file", side_effect=fake_single):
            out_files = file_process.process(
                conv, _make_test_console(), lambda p="": "y", ["PNG"], "JPG",
                [str(tiny), str(med), str(huge)], jobs=1, overwrite=True, interactive=False, use_cache=False,
            )
        self.assertEqual(len(out_files), 3)
        self.assertEqual(submitted_order, ["c_huge.png", "b_med.png", "a_tiny.png"])

        # jobs=3 with HAS_RICH=False runs across multiple worker threads
        thread_ids.clear()
        with patch("customs.file_process.HAS_RICH", False), \
             patch.object(conv, "prepare_conversion", return_value=True), \
             patch("customs.file_process.process_single_file", side_effect=fake_single):
            file_process.process(
                conv, _make_test_console(), lambda p="": "y", ["PNG"], "JPG",
                [str(tiny), str(med), str(huge)], jobs=3, overwrite=True, interactive=False, use_cache=False,
            )
        self.assertGreater(len(thread_ids), 1)

    def test_parallel_bulk_handle_decompress_preserves_order(self):
        import convergent

        a1 = self.dir_path / "one.zip"
        a2 = self.dir_path / "two.zip"
        a1.write_bytes(b"zip1")
        a2.write_bytes(b"zip2")

        conv = MagicMock()
        seen_threads = set()

        def fake_decompress(path, out_dir=None, password=None):
            seen_threads.add(threading.get_ident())
            if str(path).endswith("one.zip"):
                time.sleep(0.03)
            return True, "", Path(path).with_suffix("")

        conv.decompress.side_effect = fake_decompress
        moved_args = []

        with patch("convergent.prompt_move_files", side_effect=lambda c, gc, gi, dirs, original_files=None: moved_args.append(dirs)):
            ok = convergent.handle_decompress(
                conv, [str(a1), str(a2)], _make_test_console(),
                get_char=lambda p="": "\n",
                get_input=lambda p="": "",
                flush_stdin=lambda: None,
                clean_paths=lambda raw: [],
            )

        self.assertTrue(ok)
        self.assertEqual(moved_args[0], [a1.with_suffix(""), a2.with_suffix("")])
        self.assertGreaterEqual(len(seen_threads), 1)


class TestWebmAudioCopyAndMcpTarFix(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_webm_uses_row_mt_and_cpu_used_4(self):
        enc, flags, _ = get_video_encoder("WEBM", "auto")
        self.assertEqual(enc, "libvpx-vp9")
        self.assertIn("-row-mt", flags)
        self.assertEqual(flags[flags.index("-row-mt") + 1], "1")
        self.assertIn("-cpu-used", flags)
        self.assertEqual(flags[flags.index("-cpu-used") + 1], "4")

        src = self.dir_path / "clip.mp4"
        src.write_bytes(b"mp4")
        for br in (None, "1M"):
            with patch("modules.video.run_command", return_value=(True, "")) as mock_run:
                ok, err = video_mod.convert_video(src, "WEBM", bitrate=br)
            self.assertTrue(ok, err)
            cmd = mock_run.call_args[0][0]
            self.assertIn("-row-mt", cmd)
            self.assertEqual(cmd[cmd.index("-row-mt") + 1], "1")
            self.assertIn("-cpu-used", cmd)
            self.assertEqual(cmd[cmd.index("-cpu-used") + 1], "4")

    def test_video_transcode_audio_stream_copy_and_fallback(self):
        src = self.dir_path / "vp9_aac.webm"
        src.write_bytes(b"webm")

        # Video needs transcoding (vp9 -> h264), audio is already AAC -> -c:a copy
        with patch("modules.video._probe_stream_codecs", return_value=({"vp9"}, {"aac"})), \
             patch("modules.video.get_video_encoder", return_value=("libx264", ["-pix_fmt", "yuv420p"], "x264")), \
             patch("modules.video.run_command", return_value=(True, "")) as mock_run:
            ok, err = video_mod.convert_video(src, "MP4")
        self.assertTrue(ok, err)
        cmd = mock_run.call_args[0][0]
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "copy")

        # If -c:a copy fails on software libx264, retries with -c:a aac
        with patch("modules.video._probe_stream_codecs", return_value=({"vp9"}, {"aac"})), \
             patch("modules.video.get_video_encoder", return_value=("libx264", ["-pix_fmt", "yuv420p"], "x264")), \
             patch("modules.video.run_command", side_effect=[(False, "audio copy err"), (True, "")]) as mock_run:
            ok, err = video_mod.convert_video(src, "MP4")
        self.assertTrue(ok, err)
        self.assertEqual(mock_run.call_count, 2)
        self.assertEqual(mock_run.call_args_list[0][0][0][mock_run.call_args_list[0][0][0].index("-c:a") + 1], "copy")
        self.assertEqual(mock_run.call_args_list[1][0][0][mock_run.call_args_list[1][0][0].index("-c:a") + 1], "aac")

    def test_audio_extraction_and_m4a_aac_copy_with_fallback(self):
        src_mp4 = self.dir_path / "clip.mp4"
        src_mp4.write_bytes(b"mp4")

        # Video -> M4A when source audio is AAC uses -vn -c:a copy
        with patch("modules.video._probe_stream_codecs", return_value=({"h264"}, {"aac"})), \
             patch("modules.video.run_command", return_value=(True, "")) as mock_run:
            ok, err = video_mod.convert_video(src_mp4, "M4A")
        self.assertTrue(ok, err)
        cmd = mock_run.call_args[0][0]
        self.assertIn("-vn", cmd)
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "copy")

        # Explicit bitrate forces re-encode instead of copy
        with patch("modules.video._probe_stream_codecs", return_value=({"h264"}, {"aac"})), \
             patch("modules.video.run_command", return_value=(True, "")) as mock_run:
            ok, err = video_mod.convert_video(src_mp4, "M4A", bitrate="192k")
        self.assertTrue(ok, err)
        cmd = mock_run.call_args[0][0]
        self.assertNotIn("copy", cmd)

        # M4A -> AAC audio copy + fallback
        src_m4a = self.dir_path / "song.m4a"
        src_m4a.write_bytes(b"m4a")
        with patch("modules.audio._probe_audio_codecs", return_value={"aac"}), \
             patch("modules.audio.run_command", side_effect=[(False, "mux fail"), (True, "")]) as mock_run:
            ok, err = audio_mod.convert_audio(src_m4a, "AAC")
        self.assertTrue(ok, err)
        self.assertEqual(mock_run.call_count, 2)
        self.assertEqual(mock_run.call_args_list[0][0][0][mock_run.call_args_list[0][0][0].index("-c:a") + 1], "copy")
        self.assertEqual(mock_run.call_args_list[1][0][0][mock_run.call_args_list[1][0][0].index("-c:a") + 1], "aac")

    def test_mcp_decompress_does_not_pre_scan_tarfile_with_python(self):
        from mcp_server import server as mcp_srv

        payload = self.dir_path / "hello.txt"
        payload.write_text("tar payload", encoding="utf-8")
        tgz = self.dir_path / "bundle.tar.gz"
        with tarfile.open(tgz, "w:gz") as tf:
            tf.add(payload, arcname="hello.txt")

        dest = self.dir_path / "extracted"

        with patch("tarfile.open", side_effect=AssertionError("MCP decompress must not pre-read tar.gz in pure Python")):
            res = mcp_srv.decompress(str(tgz), output_dir=str(dest), overwrite=True)

        self.assertTrue(res["success"], res)
        self.assertEqual(res["extracted_files_count"], 1)
        self.assertTrue((dest / "hello.txt").exists())


if __name__ == "__main__":
    unittest.main()
