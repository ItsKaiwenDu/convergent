import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from customs.cache import (
    HEAD_TAIL_SIZE,
    PARTIAL_THRESHOLD,
    CacheManager,
    get_file_fingerprint,
    get_params_hash,
    make_cache_key,
)


class TestCache(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)
        self.db_path = self.dir_path / "test_cache.sqlite"
        self.cache_mgr = CacheManager(db_path=self.db_path, ttl_days=30.0)

    def tearDown(self):
        self.cache_mgr.close()
        self.temp_dir.cleanup()

    def test_params_hash_deterministic(self):
        params1 = {"target": "PNG", "fps": 30, "bitrate": "192k", "strip_metadata": True}
        params2 = {"strip_metadata": True, "bitrate": "192k", "fps": 30, "target": "PNG"}

        h1 = get_params_hash(params1)
        h2 = get_params_hash(params2)
        self.assertEqual(h1, h2)
        self.assertIsInstance(h1, str)
        self.assertEqual(len(h1), 32)

    def test_make_cache_key(self):
        src_path = self.dir_path / "sample.jpg"
        params = {"target": "PNG"}
        key1 = make_cache_key(src_path, params)
        key2 = make_cache_key(src_path, params)
        self.assertEqual(key1, key2)
        self.assertEqual(len(key1), 32)

    def test_fingerprint_small_file(self):
        small_file = self.dir_path / "small.txt"
        content = b"Hello, Convergent Cache!"
        small_file.write_bytes(content)

        file_hash, mtime, size = get_file_fingerprint(small_file)
        self.assertEqual(size, len(content))
        self.assertGreater(mtime, 0)
        self.assertIsInstance(file_hash, str)
        self.assertEqual(len(file_hash), 32)

    def test_fingerprint_large_file(self):
        large_file = self.dir_path / "large.bin"
        file_size = PARTIAL_THRESHOLD + 1024 * 1024  # 11MB
        with open(large_file, "wb") as f:
            f.write(b"A" * HEAD_TAIL_SIZE)
            f.seek(file_size - 100)
            f.write(b"Z" * 100)

        file_hash, mtime, size = get_file_fingerprint(large_file)
        self.assertEqual(size, file_size)
        self.assertGreater(mtime, 0)
        self.assertEqual(len(file_hash), 32)

    def test_cache_hit_and_miss_lifecycle(self):
        src = self.dir_path / "photo.jpg"
        src.write_bytes(b"image binary data")
        out = self.dir_path / "photo.png"
        out.write_bytes(b"png binary data")
        params = {"target": "PNG", "strip_metadata": False}

        is_valid, reason = self.cache_mgr.is_cached_valid(src, out, params)
        self.assertFalse(is_valid)
        self.assertEqual(reason, "miss")

        self.cache_mgr.save(src, out, params)

        is_valid, reason = self.cache_mgr.is_cached_valid(src, out, params)
        self.assertTrue(is_valid)
        self.assertTrue(reason.startswith("blake2b:"))

        out.unlink()
        is_valid, reason = self.cache_mgr.is_cached_valid(src, out, params)
        self.assertFalse(is_valid)
        self.assertEqual(reason, "output missing")

        out.write_bytes(b"png binary data")

        time.sleep(0.01)
        src.write_bytes(b"mutated binary data")
        is_valid, reason = self.cache_mgr.is_cached_valid(src, out, params)
        self.assertFalse(is_valid)
        self.assertEqual(reason, "hash mismatch")

    def test_cache_ttl_expiration(self):
        ttl_mgr = CacheManager(db_path=self.dir_path / "ttl_cache.sqlite", ttl_days=1.0 / 86400.0)
        try:
            src = self.dir_path / "doc.md"
            src.write_bytes(b"# Test Markdown")
            out = self.dir_path / "doc.pdf"
            out.write_bytes(b"%PDF-1.4")
            params = {"target": "PDF"}

            ttl_mgr.save(src, out, params)
            is_valid, _ = ttl_mgr.is_cached_valid(src, out, params)
            self.assertTrue(is_valid)

            cur = ttl_mgr.conn.cursor()
            cur.execute("UPDATE entries SET last_accessed_at = last_accessed_at - 100, created_at = created_at - 100")
            ttl_mgr.conn.commit()

            is_valid, reason = ttl_mgr.is_cached_valid(src, out, params)
            self.assertFalse(is_valid)
            self.assertEqual(reason, "expired")
        finally:
            ttl_mgr.close()

    def test_cache_stats_and_prune(self):
        src1 = self.dir_path / "a.jpg"
        src1.write_bytes(b"a")
        out1 = self.dir_path / "a.png"
        out1.write_bytes(b"a_out")

        src2 = self.dir_path / "b.jpg"
        src2.write_bytes(b"b")
        out2 = self.dir_path / "b.png"
        out2.write_bytes(b"b_out")

        self.cache_mgr.save(src1, out1, {"target": "PNG"})
        self.cache_mgr.save(src2, out2, {"target": "PNG"})

        stats = self.cache_mgr.stats()
        self.assertEqual(stats["count"], 2)
        self.assertGreater(stats["size_bytes"], 0)
        self.assertIn("oldest_entry", stats)
        self.assertIn("newest_entry", stats)

        cur = self.cache_mgr.conn.cursor()
        old_time = time.time() - (35 * 86400)
        cur.execute(
            "UPDATE entries SET last_accessed_at = ?, created_at = ? WHERE src_path = ?",
            (old_time, old_time, str(src1.resolve())),
        )
        self.cache_mgr.conn.commit()

        deleted = self.cache_mgr.prune()
        self.assertEqual(deleted, 1)
        self.assertEqual(self.cache_mgr.stats()["count"], 1)

    def test_cache_out_size_validation_and_relocation(self):
        src = self.dir_path / "doc.md"
        src.write_bytes(b"# Sample Document")
        out = self.dir_path / "doc.pdf"
        out.write_bytes(b"%PDF-1.4 fake pdf binary data")
        params = {"target": "PDF"}

        self.cache_mgr.save(src, out, params)
        is_valid, _ = self.cache_mgr.is_cached_valid(src, out, params)
        self.assertTrue(is_valid)

        out.write_bytes(b"")
        is_valid, reason = self.cache_mgr.is_cached_valid(src, out, params)
        self.assertFalse(is_valid)
        self.assertEqual(reason, "output empty")

        out.write_bytes(b"%PDF-1.4 altered data with different size")
        is_valid, reason = self.cache_mgr.is_cached_valid(src, out, params)
        self.assertFalse(is_valid)
        self.assertEqual(reason, "output size mismatch")

        out.write_bytes(b"%PDF-1.4 fake pdf binary data")
        new_out = self.dir_path / "custom_doc.pdf"
        out.rename(new_out)
        self.cache_mgr.update_output_path(out, new_out)

        is_valid, _ = self.cache_mgr.is_cached_valid(src, new_out, params)
        self.assertTrue(is_valid)

    def test_cache_destination_mismatch_and_mtime_change(self):
        src_file = self.dir_path / "data.bin"
        src_file.write_bytes(b"data" * 100)
        out1 = self.dir_path / "out1.dat"
        out2 = self.dir_path / "out2.dat"
        out1.write_bytes(b"out data")
        out2.write_bytes(b"out data")

        params = {"target": "DAT"}
        self.cache_mgr.save(src_file, out1, params)

        is_valid, reason = self.cache_mgr.is_cached_valid(src_file, out2, params)
        self.assertFalse(is_valid)
        self.assertEqual(reason, "output path mismatch")

        large_src = self.dir_path / "large.bin"
        large_out = self.dir_path / "large.out"
        large_src.write_bytes(b"0" * (PARTIAL_THRESHOLD + 1024))
        large_out.write_bytes(b"done")

        self.cache_mgr.save(large_src, large_out, params)
        stat = large_src.stat()
        os.utime(large_src, (stat.st_atime, stat.st_mtime + 5.0))

        is_valid_large, reason_large = self.cache_mgr.is_cached_valid(large_src, large_out, params)
        self.assertFalse(is_valid_large)
        self.assertEqual(reason_large, "mtime changed")

    def test_cache_output_corruption_rejection(self):
        src = self.dir_path / "sample.jpg"
        src.write_bytes(b"image_bytes_12345")
        out = self.dir_path / "sample.png"
        out.write_bytes(b"A" * 100)
        params = {"target": "PNG"}
        self.cache_mgr.save(src, out, params)
        valid, _ = self.cache_mgr.is_cached_valid(src, out, params)
        self.assertTrue(valid)

        out.write_bytes(b"B" * 100)
        valid_corrupt, msg_corrupt = self.cache_mgr.is_cached_valid(src, out, params)
        self.assertFalse(valid_corrupt)
        self.assertIn("content modified", msg_corrupt)

    def test_cache_directory_manifest_mtime_invalidation(self):
        src = self.dir_path / "in.pdf"
        src.write_text("pdf-content")
        out_dir = self.dir_path / "out_pages"
        out_dir.mkdir()
        p1 = out_dir / "page_001.jpg"
        p1.write_bytes(b"image-data-1")
        params = {"target": "JPG"}

        self.cache_mgr.save(src, out_dir, params)
        is_valid, _ = self.cache_mgr.is_cached_valid(src, out_dir, params)
        self.assertTrue(is_valid)

        time.sleep(0.01)
        p1.write_bytes(b"image-data-2")
        is_valid, reason = self.cache_mgr.is_cached_valid(src, out_dir, params)
        self.assertFalse(is_valid)
        self.assertEqual(reason, "output content modified")

    def test_cache_large_file_mtime_invalidation(self):
        src = self.dir_path / "in.mov"
        src.write_bytes(b"A" * 100)
        out_file = self.dir_path / "out.mp4"
        out_file.write_bytes(b"B" * (PARTIAL_THRESHOLD + 100))
        params = {"target": "MP4"}

        self.cache_mgr.save(src, out_file, params)
        is_valid, _ = self.cache_mgr.is_cached_valid(src, out_file, params)
        self.assertTrue(is_valid)

        time.sleep(0.01)
        os.utime(out_file, None)
        is_valid, reason = self.cache_mgr.is_cached_valid(src, out_file, params)
        self.assertFalse(is_valid)
        self.assertEqual(reason, "output mtime changed")

    def test_cache_invalidation_preserved_mtime_hash_check(self):
        src_file = self.dir_path / "doc.txt"
        dest_file = self.dir_path / "doc.pdf"
        src_file.write_text("AAAA_ORIGINAL_CONTENT_1234")
        dest_file.write_text("FAKE_PDF_OUTPUT")

        params = {"target": "PDF"}
        self.cache_mgr.save(src_file, dest_file, params)

        is_valid, reason = self.cache_mgr.is_cached_valid(src_file, dest_file, params)
        self.assertTrue(is_valid)
        self.assertTrue(reason.startswith("blake2b:"))

        stat_before = src_file.stat()
        src_file.write_text("BBBB_MUTATED_CONTENT_1234")
        os.utime(src_file, (stat_before.st_atime, stat_before.st_mtime))

        is_valid, reason = self.cache_mgr.is_cached_valid(src_file, dest_file, params)
        self.assertFalse(is_valid)
        self.assertEqual(reason, "hash mismatch")

    def test_cache_lazy_migration_and_throttled_startup_prune(self):
        db_path = self.dir_path / "migration_cache.sqlite"
        mgr1 = CacheManager(db_path=db_path, ttl_days=30.0)
        version = mgr1.conn.execute("PRAGMA user_version;").fetchone()[0]
        self.assertEqual(version, 1)
        mgr1.close()

        with patch.object(CacheManager, "prune") as mock_prune:
            mgr2 = CacheManager(db_path=db_path, ttl_days=30.0)
            mock_prune.assert_not_called()
            mgr2.close()


if __name__ == "__main__":
    unittest.main()
