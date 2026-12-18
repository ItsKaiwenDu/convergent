import os
import shutil
import struct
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

from customs.run_command import set_request_context
from modules import (
    combine,
    compress,
    decompress,
    image,
    macos_image,
    ocr,
    pdf_engine,
    pdf_manip,
    resize,
    split,
)


def _make_text_pdf(path: Path, page_texts) -> Path:
    """Create a real multi-page PDF via Ghostscript PostScript.

    Pages with None or '' produce blank/image-like pages with no embedded text;
    pages with non-empty strings embed selectable Helvetica text.
    """
    ps_parts = []
    for txt in page_texts:
        if txt:
            esc = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ps_parts.append(f"/Helvetica findfont 18 scalefont setfont 72 700 moveto ({esc}) show showpage")
        else:
            # Draw a colored rectangle (no text operators) to simulate a scanned/image page
            ps_parts.append("0.2 0.4 0.8 setrgbcolor 50 50 200 200 rectfill showpage")
    subprocess.run(
        [
            "gs",
            "-sDEVICE=pdfwrite",
            "-dDEVICEWIDTHPOINTS=612",
            "-dDEVICEHEIGHTPOINTS=792",
            f"-sOutputFile={path}",
            "-dBATCH",
            "-dNOPAUSE",
            "-c",
            " ".join(ps_parts),
        ],
        check=True,
        capture_output=True,
    )
    return path


class TestPDFStructuralEngineAndParallelRender(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    @unittest.skipUnless(bool(shutil.which("gs")), "Ghostscript required to build sample PDFs")
    def test_fast_page_count_uses_pypdf_without_subprocess(self):
        pdf = _make_text_pdf(self.dir_path / "five.pdf", [f"Page {i}" for i in range(1, 6)])
        with patch("subprocess.run", side_effect=AssertionError("Should not spawn subprocess for valid PDF")):
            self.assertEqual(pdf_engine.get_pdf_page_count_fast(pdf), 5)
            self.assertEqual(combine.get_pdf_page_count(str(pdf)), 5)
            self.assertEqual(split.get_pdf_page_count(str(pdf)), 5)

    def test_page_count_qpdf_fast_path_when_no_python_pdf_libs(self):
        pdf = self.dir_path / "dummy.pdf"
        pdf.write_bytes(b"%PDF-1.4 dummy")
        fake_res = MagicMock(returncode=0, stdout="12\n", stderr="")
        with patch("modules.pdf_engine._get_fitz", return_value=None), \
             patch("modules.pdf_engine._get_pikepdf", return_value=None), \
             patch("modules.pdf_engine._get_pypdf", return_value=None), \
             patch("modules.pdf_engine.shutil.which", side_effect=lambda c: "/usr/bin/qpdf" if c == "qpdf" else None), \
             patch("modules.pdf_engine.subprocess.run", return_value=fake_res) as mock_run:
            self.assertEqual(pdf_engine.get_pdf_page_count_fast(pdf), 12)
        self.assertEqual(mock_run.call_args[0][0][:2], ["qpdf", "--show-npages"])

    @unittest.skipUnless(bool(shutil.which("gs")), "Ghostscript required to build sample PDFs")
    def test_structural_pdf_merge_skips_ghostscript(self):
        p1 = _make_text_pdf(self.dir_path / "a.pdf", ["Alpha 1", "Alpha 2"])
        p2 = _make_text_pdf(self.dir_path / "b.pdf", ["Beta 1", "Beta 2", "Beta 3"])
        out_pdf = self.dir_path / "merged.pdf"

        with patch("modules.combine.run_command", side_effect=AssertionError("Should merge structurally without gs")):
            res = combine.combine_pdfs([str(p1), str(p2)], output_path=str(out_pdf), interactive=False)

        self.assertEqual(res, out_pdf)
        self.assertTrue(out_pdf.exists())
        self.assertEqual(pdf_engine.get_pdf_page_count_fast(out_pdf), 5)
        texts = ocr._extract_pdf_text_per_page(out_pdf)
        self.assertIn("Alpha 1", texts[0])
        self.assertIn("Beta 3", texts[4])

    def test_structural_pdf_merge_prefers_qpdf_and_falls_back_to_gs(self):
        p1 = self.dir_path / "x.pdf"
        p2 = self.dir_path / "y.pdf"
        p1.write_bytes(b"corrupt1")
        p2.write_bytes(b"corrupt2")
        out_pdf = self.dir_path / "out.pdf"

        def fake_qpdf(cmd, **kwargs):
            if cmd[0] == "qpdf":
                Path(cmd[-1]).write_bytes(b"%PDF-1.4 merged-by-qpdf")
                return True, ""
            return False, "unexpected"

        with patch("modules.pdf_engine.shutil.which", side_effect=lambda c: "/usr/bin/qpdf" if c == "qpdf" else None), \
             patch("modules.pdf_engine.run_command", side_effect=fake_qpdf) as mock_qpdf:
            ok, err = pdf_engine.merge_pdfs_fast([p1, p2], out_pdf)
        self.assertTrue(ok, err)
        self.assertEqual(mock_qpdf.call_args[0][0][:3], ["qpdf", "--empty", "--pages"])
        self.assertTrue(out_pdf.exists())

        # When qpdf and in-process parsers fail, combine_pdfs falls back to gs
        out_gs = self.dir_path / "out_gs.pdf"

        def fake_gs(cmd, **kwargs):
            out_arg = next(a for a in cmd if a.startswith("-sOUTPUTFILE="))
            Path(out_arg.split("=", 1)[1]).write_bytes(b"%PDF-1.4 gs")
            return True, ""

        with patch("modules.combine.merge_pdfs_fast", return_value=(False, "fast fail")), \
             patch("modules.combine.run_command", side_effect=fake_gs) as mock_gs:
            res = combine.combine_pdfs([str(p1), str(p2)], output_path=str(out_gs), interactive=False)
        self.assertEqual(res, out_gs)
        self.assertEqual(mock_gs.call_args[0][0][0], "gs")

    @unittest.skipUnless(bool(shutil.which("gs")), "Ghostscript required to build sample PDFs")
    def test_structural_pdf_split_pages_ranges_parts_skips_ghostscript(self):
        src = _make_text_pdf(self.dir_path / "book.pdf", [f"Chapter {i}" for i in range(1, 7)])

        with patch("modules.split.run_command", side_effect=AssertionError("Should split structurally without gs")):
            # 1. Individual pages
            pages_dir = self.dir_path / "split_pages"
            res_pages = split.split_pdf(str(src), mode="pages", output_dir=str(pages_dir), interactive=False)
            self.assertEqual(res_pages, pages_dir)
            gen_pages = [Path(p).name for p in split.get_split_generated_files()]
            self.assertEqual(gen_pages, [f"page_{i:03d}.pdf" for i in range(1, 7)])
            self.assertEqual(pdf_engine.get_pdf_page_count_fast(pages_dir / "page_003.pdf"), 1)

            # 2. Custom ranges
            ranges_dir = self.dir_path / "split_ranges"
            res_ranges = split.split_pdf(
                str(src), mode="ranges", ranges="1-2,3-4,5-6", output_dir=str(ranges_dir), interactive=False
            )
            self.assertEqual(res_ranges, ranges_dir)
            gen_ranges = [Path(p).name for p in split.get_split_generated_files()]
            self.assertEqual(gen_ranges, ["part_1_1-2.pdf", "part_2_3-4.pdf", "part_3_5-6.pdf"])
            self.assertEqual(pdf_engine.get_pdf_page_count_fast(ranges_dir / "part_2_3-4.pdf"), 2)

            # 3. N parts
            parts_dir = self.dir_path / "split_parts"
            res_parts = split.split_pdf(
                str(src), mode="parts", num_parts=2, output_dir=str(parts_dir), interactive=False
            )
            self.assertEqual(res_parts, parts_dir)
            gen_parts = [Path(p).name for p in split.get_split_generated_files()]
            self.assertEqual(gen_parts, ["part_1_1-3.pdf", "part_2_4-6.pdf"])
            self.assertEqual(pdf_engine.get_pdf_page_count_fast(parts_dir / "part_1_1-3.pdf"), 3)

    def test_structural_pdf_split_qpdf_paths_and_cancellation(self):
        src = self.dir_path / "doc.pdf"
        src.write_bytes(b"%PDF-1.4")

        def fake_qpdf(cmd, **kwargs):
            if "--split-pages" in cmd:
                out_base = Path(cmd[-1])
                (out_base.parent / "qpdf_page-1.pdf").write_bytes(b"%PDF p1")
                (out_base.parent / "qpdf_page-2.pdf").write_bytes(b"%PDF p2")
                return True, ""
            if "--pages" in cmd:
                Path(cmd[-1]).write_bytes(b"%PDF range")
                return True, ""
            return False, "bad"

        staging = self.dir_path / "stg"
        staging.mkdir()
        with patch("modules.pdf_engine.shutil.which", side_effect=lambda c: "/usr/bin/qpdf" if c == "qpdf" else None), \
             patch("modules.pdf_engine.run_command", side_effect=fake_qpdf):
            ok, files, err = pdf_engine.split_pdf_pages_fast(src, staging)
            self.assertTrue(ok, err)
            self.assertEqual([f.name for f in files], ["page_001.pdf", "page_002.pdf"])

            r_dir = self.dir_path / "r"
            r_dir.mkdir()
            handled, results = pdf_engine.split_pdf_ranges_fast(
                src,
                [(1, 1, 2, r_dir / "part_1_1-2.pdf"), (2, 3, 4, r_dir / "part_2_3-4.pdf")],
            )
            self.assertTrue(handled)
            self.assertEqual(len(results), 2)
            self.assertTrue(all(r[2] for r in results))

        # Cancellation prevents work
        cancel_evt = threading.Event()
        cancel_evt.set()
        set_request_context("cancel_pdf_test", cancel_evt)
        try:
            ok_c, _, err_c = pdf_engine.split_pdf_pages_fast(src, staging)
            self.assertFalse(ok_c)
            self.assertIn("cancelled", err_c.lower())
        finally:
            set_request_context(None, None)

    @unittest.skipUnless(bool(shutil.which("gs")), "Ghostscript required")
    def test_parallel_gs_pdf_to_image_real_10_pages(self):
        pdf = _make_text_pdf(self.dir_path / "ten.pdf", [f"Slide {i}" for i in range(1, 11)])
        out_dir = self.dir_path / "ten_images"
        gs_cmds = []
        orig_run = pdf_manip.run_command

        def spy_run(cmd, **kwargs):
            gs_cmds.append(cmd)
            return orig_run(cmd, **kwargs)

        with patch("modules.pdf_manip.run_command", side_effect=spy_run), \
             patch("modules.pdf_manip.shutil.which", side_effect=lambda c: shutil.which(c) if c == "gs" else None):
            ok, err = pdf_manip.convert_pdf_to_image(str(pdf), "png", dpi=72, output_dir=str(out_dir))

        self.assertTrue(ok, err)
        pages = sorted(p.name for p in out_dir.glob("page_*.png"))
        self.assertEqual(pages, [f"page_{i:03d}.png" for i in range(1, 11)])
        # Verify parallel chunking via -dFirstPage / -dLastPage across multiple workers
        self.assertGreaterEqual(len(gs_cmds), 2)
        self.assertTrue(all(any(a.startswith("-dFirstPage=") for a in c) for c in gs_cmds))
        self.assertTrue(all(any(a.startswith("-dLastPage=") for a in c) for c in gs_cmds))

    def test_pdf_to_image_mocked_pdftoppm_and_mutool_parallel_paths(self):
        pdf = self.dir_path / "multi.pdf"
        pdf.write_bytes(b"%PDF-1.4 " + b"0" * 100)

        # Test pdftoppm parallel chunking (>= 4 pages)
        ppm_cmds = []

        def fake_ppm(cmd, **kwargs):
            ppm_cmds.append(cmd)
            if cmd[0] == "pdftoppm":
                f_page = int(cmd[cmd.index("-f") + 1])
                l_page = int(cmd[cmd.index("-l") + 1])
                prefix = Path(cmd[-1])
                for pno in range(f_page, l_page + 1):
                    (prefix.parent / f"{prefix.name}-{pno:02d}.png").write_bytes(f"p{pno}".encode())
                return True, ""
            return False, "unexpected"

        out_ppm = self.dir_path / "ppm_out"
        with patch("modules.pdf_engine._get_fitz", return_value=None), \
             patch("modules.pdf_engine.get_pdf_page_count_fast", return_value=6), \
             patch("modules.pdf_manip.shutil.which", side_effect=lambda c: "/usr/bin/pdftoppm" if c == "pdftoppm" else None), \
             patch("modules.pdf_manip.run_command", side_effect=fake_ppm):
            ok, err = pdf_manip.convert_pdf_to_image(str(pdf), "png", dpi=150, output_dir=str(out_ppm))

        self.assertTrue(ok, err)
        self.assertGreaterEqual(len(ppm_cmds), 2)
        produced = sorted(p.name for p in (out_ppm / "multi_images").glob("page_*.png"))
        self.assertEqual(produced, [f"page_{i:03d}.png" for i in range(1, 7)])

        # Test mutool parallel chunking (>= 4 pages)
        mutool_cmds = []

        def fake_mutool(cmd, **kwargs):
            mutool_cmds.append(cmd)
            if cmd[0] == "mutool":
                s_str, e_str = cmd[-1].split("-")
                out_pat = cmd[cmd.index("-o") + 1]
                for idx in range(1, int(e_str) - int(s_str) + 2):
                    Path(out_pat.replace("%03d", f"{idx:03d}")).write_bytes(b"png")
                return True, ""
            return False, "unexpected"

        out_mu = self.dir_path / "mu_out"
        with patch("modules.pdf_engine._get_fitz", return_value=None), \
             patch("modules.pdf_engine.get_pdf_page_count_fast", return_value=6), \
             patch("modules.pdf_manip.shutil.which", side_effect=lambda c: "/usr/bin/mutool" if c == "mutool" else None), \
             patch("modules.pdf_manip.run_command", side_effect=fake_mutool):
            ok2, err2 = pdf_manip.convert_pdf_to_image(str(pdf), "png", dpi=150, output_dir=str(out_mu))

        self.assertTrue(ok2, err2)
        self.assertGreaterEqual(len(mutool_cmds), 2)
        produced_mu = sorted(p.name for p in (out_mu / "multi_images").glob("page_*.png"))
        self.assertEqual(produced_mu, [f"page_{i:03d}.png" for i in range(1, 7)])


class TestTextFirstPdfOCR(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    @unittest.skipUnless(bool(shutil.which("gs")), "Ghostscript required to build sample PDFs")
    def test_digital_pdf_bypasses_rendering_and_ocr(self):
        pdf = _make_text_pdf(
            self.dir_path / "digital.pdf",
            ["Hello World Invoice 1001", "Second Digital Page Summary", "Final Page Total 42"],
        )

        with patch("modules.ocr._convert_pdf_to_temp_images", side_effect=AssertionError("Must not render digital PDF")), \
             patch("modules.ocr._ocr_tesseract", side_effect=AssertionError("Must not invoke tesseract")), \
             patch("modules.ocr._ocr_macos_native", side_effect=AssertionError("Must not invoke Vision")):
            ok, err = ocr.convert_image_to_text(pdf, "TXT")

        self.assertTrue(ok, err)
        txt = pdf.with_suffix(".txt").read_text(encoding="utf-8")
        self.assertIn("Hello World Invoice 1001", txt)
        self.assertIn("Second Digital Page Summary", txt)
        self.assertIn("Final Page Total 42", txt)
        self.assertLess(txt.index("Invoice 1001"), txt.index("Second Digital"))
        self.assertLess(txt.index("Second Digital"), txt.index("Total 42"))

    @unittest.skipUnless(bool(shutil.which("gs")), "Ghostscript required to build sample PDFs")
    def test_hybrid_pdf_ocrs_only_scanned_pages_in_order(self):
        # Page 1: digital, Page 2: image/blank (needs OCR), Page 3: digital
        pdf = _make_text_pdf(
            self.dir_path / "hybrid.pdf",
            ["Digital Header Page One", "", "Digital Footer Page Three"],
        )

        ocr_calls = []

        def fake_tess(img_path: Path):
            ocr_calls.append(img_path.name)
            return "OCR SCANNED MIDDLE PAGE"

        with patch("modules.ocr.HAS_MACOS_VISION", False), \
             patch("modules.ocr._ocr_tesseract", side_effect=fake_tess):
            ok, err = ocr.convert_image_to_text(pdf, "TXT")

        self.assertTrue(ok, err)
        self.assertEqual(len(ocr_calls), 1, f"Expected OCR on only page 2, got calls: {ocr_calls}")
        txt = pdf.with_suffix(".txt").read_text(encoding="utf-8")
        self.assertIn("Digital Header Page One", txt)
        self.assertIn("OCR SCANNED MIDDLE PAGE", txt)
        self.assertIn("Digital Footer Page Three", txt)
        self.assertLess(txt.index("Digital Header Page One"), txt.index("OCR SCANNED MIDDLE PAGE"))
        self.assertLess(txt.index("OCR SCANNED MIDDLE PAGE"), txt.index("Digital Footer Page Three"))

    @unittest.skipUnless(bool(shutil.which("gs")), "Ghostscript required to build sample PDFs")
    def test_real_encrypted_pdf_rejected_immediately_without_output(self):
        import pypdf

        plain = _make_text_pdf(self.dir_path / "plain.pdf", ["Top Secret Document"])
        enc_pdf = self.dir_path / "locked.pdf"
        writer = pypdf.PdfWriter()
        writer.append(pypdf.PdfReader(str(plain)))
        writer.encrypt("s3cr3t!")
        with open(enc_pdf, "wb") as fh:
            writer.write(fh)

        with patch("modules.ocr._convert_pdf_to_temp_images", side_effect=AssertionError("Should reject encrypted PDF before render")):
            ok, err = ocr.convert_image_to_text(enc_pdf, "TXT")

        self.assertFalse(ok)
        self.assertIn("encrypted or password-protected PDF", err)
        self.assertFalse(enc_pdf.with_suffix(".txt").exists())

    @unittest.skipUnless(bool(shutil.which("gs")), "Ghostscript required to build sample PDFs")
    def test_pure_scanned_pdf_falls_through_to_render_and_ocr(self):
        pdf = _make_text_pdf(self.dir_path / "scanned.pdf", ["", ""])
        with patch("modules.ocr.HAS_MACOS_VISION", False), \
             patch("modules.ocr._ocr_tesseract", side_effect=lambda p: f"OCR-{p.stem}") as mock_tess:
            ok, err = ocr.convert_image_to_text(pdf, "TXT")
        self.assertTrue(ok, err)
        self.assertEqual(mock_tess.call_count, 2)
        txt = pdf.with_suffix(".txt").read_text(encoding="utf-8")
        self.assertIn("OCR-", txt)

    def test_pdftotext_cli_fallback_when_python_libs_unavailable(self):
        pdf = self.dir_path / "cli_text.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        with patch("modules.pdf_engine._get_fitz", return_value=None), \
             patch("modules.pdf_engine._get_pypdf", return_value=None), \
             patch("modules.ocr.shutil.which", side_effect=lambda c: "/usr/bin/pdftotext" if c == "pdftotext" else None), \
             patch("modules.ocr.run_command_output", return_value=(0, "Page One Digital\fPage Two Digital\f", "")), \
             patch("modules.ocr._convert_pdf_to_temp_images", side_effect=AssertionError("Must bypass render")):
            ok, err = ocr.convert_image_to_text(pdf, "TXT")
        self.assertTrue(ok, err)
        self.assertEqual(pdf.with_suffix(".txt").read_text(encoding="utf-8"), "Page One Digital\n\nPage Two Digital")


class TestMultiCoreArchives(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    @unittest.skipUnless(bool(shutil.which("tar") and shutil.which("xz")), "tar and xz required")
    def test_e2e_tar_xz_multicore_roundtrip(self):
        src = self.dir_path / "data_xz.txt"
        payload = "Convergent multi-core XZ compression test payload!\n" * 500
        src.write_text(payload, encoding="utf-8")

        comp_calls = []
        orig_comp_run = compress.run_command

        def spy_comp(cmd, **kwargs):
            comp_calls.append((cmd, kwargs.get("env")))
            return orig_comp_run(cmd, **kwargs)

        with patch("modules.compress.run_command", side_effect=spy_comp):
            ok, err, arch = compress.compress([str(src)], "pack", "TAR.XZ", output_dir=str(self.dir_path))

        self.assertTrue(ok, err)
        self.assertTrue(str(arch).endswith(".tar.xz"))
        self.assertIn("--use-compress-program=xz", comp_calls[0][0])
        self.assertEqual(comp_calls[0][1]["XZ_OPT"], "-T0")

        dec_calls = []
        orig_dec_run = decompress.run_command

        def spy_dec(cmd, **kwargs):
            dec_calls.append((cmd, kwargs.get("env")))
            return orig_dec_run(cmd, **kwargs)

        out_dir = self.dir_path / "out_xz"
        with patch("modules.decompress.run_command", side_effect=spy_dec):
            ok_d, err_d, _ = decompress.decompress(str(arch), output_dir=str(out_dir))

        self.assertTrue(ok_d, err_d)
        self.assertIn("--use-compress-program=xz -d", dec_calls[0][0])
        self.assertEqual(dec_calls[0][1]["XZ_OPT"], "-T0")
        self.assertEqual((out_dir / "data_xz.txt").read_text(encoding="utf-8"), payload)

    @unittest.skipUnless(bool(shutil.which("tar") and shutil.which("zstd")), "tar and zstd required")
    def test_e2e_tar_zst_multicore_roundtrip(self):
        src = self.dir_path / "data_zst.txt"
        payload = "Convergent multi-core ZSTD compression test payload!\n" * 500
        src.write_text(payload, encoding="utf-8")

        comp_calls = []
        orig_comp_run = compress.run_command

        def spy_comp(cmd, **kwargs):
            comp_calls.append((cmd, kwargs.get("env")))
            return orig_comp_run(cmd, **kwargs)

        with patch("modules.compress.run_command", side_effect=spy_comp):
            ok, err, arch = compress.compress([str(src)], "pack", "TZST", output_dir=str(self.dir_path))

        self.assertTrue(ok, err)
        self.assertTrue(str(arch).endswith(".tar.zst"))
        self.assertIn("--use-compress-program=zstd", comp_calls[0][0])
        self.assertEqual(comp_calls[0][1]["ZSTD_NBTHREADS"], "0")

        out_dir = self.dir_path / "out_zst"
        ok_d, err_d, _ = decompress.decompress(str(arch), output_dir=str(out_dir))
        self.assertTrue(ok_d, err_d)
        self.assertEqual((out_dir / "data_zst.txt").read_text(encoding="utf-8"), payload)

    def test_pigz_and_lbzip2_multicore_with_safe_fallback(self):
        src = self.dir_path / "file.txt"
        src.write_text("hello", encoding="utf-8")

        # pigz primary fails -> falls back cleanly to tar -czf
        comp_cmds = []

        def fake_comp(cmd, cwd=None, env=None):
            comp_cmds.append(cmd)
            if "--use-compress-program=pigz" in cmd:
                return False, "pigz error"
            out_path = Path(cmd[cmd.index("-czf") + 1])
            out_path.write_bytes(b"gz")
            return True, ""

        with patch("modules.compress.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c in ("tar", "pigz") else None), \
             patch("modules.compress.run_command", side_effect=fake_comp):
            ok, err, _ = compress.compress([str(src)], "a", "TAR.GZ", output_dir=str(self.dir_path))

        self.assertTrue(ok, err)
        self.assertEqual(len(comp_cmds), 2)
        self.assertIn("--use-compress-program=pigz", comp_cmds[0])
        self.assertIn("-czf", comp_cmds[1])

        # lbzip2 compress + decompress commands
        bz2_cmds = []

        def fake_bz2_comp(cmd, cwd=None, env=None):
            bz2_cmds.append(cmd)
            out_path = Path(cmd[cmd.index("-cf") + 1])
            out_path.write_bytes(b"bz2")
            return True, ""

        with patch("modules.compress.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c in ("tar", "lbzip2") else None), \
             patch("modules.compress.run_command", side_effect=fake_bz2_comp):
            ok2, err2, arch_bz2 = compress.compress([str(src)], "b", "TAR.BZ2", output_dir=str(self.dir_path))
        self.assertTrue(ok2, err2)
        self.assertIn("--use-compress-program=lbzip2", bz2_cmds[0])

        dec_cmds = []

        def fake_bz2_dec(cmd, cwd=None, env=None):
            dec_cmds.append(cmd)
            if "--use-compress-program=lbzip2 -d" in cmd:
                return False, "fallback test"
            return True, ""

        with patch("modules.decompress.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c in ("tar", "lbzip2") else None), \
             patch("modules.decompress.run_command", side_effect=fake_bz2_dec):
            ok3, _, _ = decompress.decompress(str(arch_bz2), output_dir=str(self.dir_path / "out_bz2"))
        self.assertTrue(ok3)
        self.assertEqual(len(dec_cmds), 2)
        self.assertIn("--use-compress-program=lbzip2 -d", dec_cmds[0])
        self.assertIn("-xjf", dec_cmds[1])


class TestInProcessImageProcessing(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_fast_in_process_image_dimensions_and_exif_orientation(self):
        from PIL import Image

        # 1. Plain PNG: read without invoking subprocess
        png = self.dir_path / "rect.png"
        Image.new("RGB", (320, 180), color=(20, 120, 220)).save(png)
        with patch("subprocess.run", side_effect=AssertionError("Must not invoke magick identify")):
            self.assertEqual(resize.get_image_dimensions(png), (320, 180))
            if sys.platform == "darwin" and macos_image.is_available():
                self.assertEqual(macos_image.get_image_dimensions(png), (320, 180))

        # 2. EXIF Orientation=6 JPEG: 200x100 stored pixels -> 100x200 oriented dimensions
        jpg = self.dir_path / "orient6.jpg"
        Image.new("RGB", (200, 100), color=(200, 40, 40)).save(jpg, format="JPEG")
        tiff = (
            b"II" + struct.pack("<HI", 42, 8)
            + struct.pack("<H", 1)
            + struct.pack("<HHII", 0x0112, 3, 1, 6)
            + struct.pack("<I", 0)
        )
        app1 = b"Exif\x00\x00" + tiff
        seg = b"\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1
        raw = jpg.read_bytes()
        jpg.write_bytes(raw[:2] + seg + raw[2:])

        with patch("subprocess.run", side_effect=AssertionError("Must not invoke magick identify")):
            self.assertEqual(resize.get_image_dimensions(jpg), (100, 200))

    def test_in_process_image_resize_crop_and_metadata_strip(self):
        from PIL import Image

        src = self.dir_path / "photo.jpg"
        im = Image.new("RGB", (400, 200), color=(40, 160, 80))
        exif = im.getexif()
        exif[0x010E] = "Private Camera Note"  # ImageDescription
        p3_icc = Path("/System/Library/ColorSync/Profiles/Display P3.icc")
        icc_bytes = p3_icc.read_bytes() if p3_icc.exists() else None
        save_kw = {"format": "JPEG", "exif": exif.tobytes()}
        if icc_bytes:
            save_kw["icc_profile"] = icc_bytes
        im.save(src, **save_kw)

        # Crop to 1:1 (200x200) and scale 50% (100x100) + strip EXIF while preserving ICC, zero magick calls!
        with patch("modules.resize.run_command", side_effect=AssertionError("Should resize in-process without magick")):
            _, ok, err, _ = resize.resize_single_file(
                src, method="1", scale_val=50.0, target_aspect="1:1", strip_metadata=True
            )
        self.assertTrue(ok, err)
        out = self.dir_path / "photo_resized.jpg"
        self.assertTrue(out.exists())
        self.assertEqual(resize.get_image_dimensions(out), (100, 100))

        with Image.open(out) as out_im:
            self.assertIsNone(out_im.getexif().get(0x010E))
            if icc_bytes:
                self.assertIsNotNone(out_im.info.get("icc_profile"))

    def test_in_process_image_conversion_webp_bmp_and_alpha_flatten(self):
        from PIL import Image

        # Transparent PNG -> WEBP and -> JPG (flattened over white) without spawning sips/magick
        rgba_png = self.dir_path / "sprite.png"
        Image.new("RGBA", (64, 48), color=(0, 0, 0, 0)).save(rgba_png)

        with patch("modules.image.run_command", side_effect=AssertionError("Should convert in-process")):
            ok_webp, err_webp = image.convert_image(rgba_png, "WEBP")
            self.assertTrue(ok_webp, err_webp)
            self.assertTrue((self.dir_path / "sprite.webp").exists())

            ok_bmp, err_bmp = image.convert_image(rgba_png, "BMP")
            self.assertTrue(ok_bmp, err_bmp)
            with Image.open(self.dir_path / "sprite.bmp") as bmp_im:
                self.assertEqual(bmp_im.getpixel((0, 0)), (255, 255, 255))

            # Force non-CoreImage path to verify Pillow JPG white flattening directly
            with patch("modules.image.macos_image.is_available", return_value=False):
                ok_jpg, err_jpg = image.convert_image(rgba_png, "JPG")
            self.assertTrue(ok_jpg, err_jpg)
            with Image.open(self.dir_path / "sprite.jpg") as jpg_im:
                r, g, b = jpg_im.getpixel((0, 0))
                self.assertGreaterEqual(min(r, g, b), 250)

    def test_coreimage_context_thread_local_caching_and_mocked_pyvips(self):
        # Verify _MacOSBridge.get_context caches per-thread
        fake_bridge = object.__new__(macos_image._MacOSBridge)
        fake_bridge._thread_local = threading.local()
        fake_bridge.cls_cicontext = 100
        fake_bridge.sel_alloc = 1
        fake_bridge.sel_init = 2
        fake_bridge.sel_context = 3
        fake_bridge.k_sw_renderer = None
        alloc_calls = [0]

        def fake_msg0(cls_or_obj, sel):
            if sel == 1:
                alloc_calls[0] += 1
                return 200 + alloc_calls[0]
            if sel == 2:
                return cls_or_obj + 1000
            return None

        fake_bridge.msg0 = fake_msg0
        c1 = fake_bridge.get_context()
        c2 = fake_bridge.get_context()
        self.assertEqual(c1, c2)
        self.assertEqual(alloc_calls[0], 1)

        # Different thread gets its own cached context
        other_ctx = []
        t = threading.Thread(target=lambda: other_ctx.append(fake_bridge.get_context()))
        t.start()
        t.join()
        self.assertEqual(alloc_calls[0], 2)
        self.assertNotEqual(other_ctx[0], c1)

        # Mocked pyvips resize path
        src = self.dir_path / "vips_in.png"
        src.write_bytes(b"fake")
        out = self.dir_path / "vips_out.png"

        fake_img = MagicMock()
        fake_img.width = 400
        fake_img.height = 200
        fake_img.hasalpha.return_value = False
        fake_img.get_typeof.return_value = 0
        fake_img.autorot.return_value = fake_img
        fake_img.crop.return_value = fake_img
        fake_img.resize.return_value = fake_img
        fake_img.write_to_file.side_effect = lambda p, **kw: Path(p).write_bytes(b"vips-png-bytes")

        fake_pyvips = MagicMock()
        fake_pyvips.Image.new_from_file.return_value = fake_img

        with patch("modules.resize.macos_image.is_available", return_value=False), \
             patch("modules.resize._get_pyvips", return_value=fake_pyvips):
            ok, err = resize._resize_image_in_process(src, out, 200, 200, 100, 100, strip_metadata=True)
        self.assertTrue(ok, err)
        fake_img.crop.assert_called_once_with(100, 0, 200, 200)
        fake_img.resize.assert_called_once()
        fake_img.write_to_file.assert_called_once_with(str(out), keep="icc")

    def test_resize_coreimage_fast_path_and_magick_fallback(self):
        src = self.dir_path / "ci.png"
        src.write_bytes(b"corrupt")

        # 1. CoreImage fast path succeeds
        def fake_ci_resize(s, o, tgt, cw, ch, fw, fh, strip_metadata=False):
            Path(o).write_bytes(b"ci-bytes")
            return True, ""

        with patch("modules.resize.sys.platform", "darwin"), \
             patch("modules.resize.macos_image.is_available", return_value=True), \
             patch("modules.resize.macos_image.resize_with_coreimage", side_effect=fake_ci_resize) as mock_ci, \
             patch("modules.resize.get_image_dimensions", return_value=(200, 100)), \
             patch("modules.resize.run_command", side_effect=AssertionError("Must not call magick")):
            _, ok, err, _ = resize.resize_single_file(src, method="1", scale_val=50.0, target_aspect="5")
        self.assertTrue(ok, err)
        mock_ci.assert_called_once()

        # 2. All in-process paths fail on corrupt bytes -> cleanly falls back to magick
        def fake_magick(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"magick-bytes")
            return True, ""

        with patch("modules.resize.macos_image.is_available", return_value=False), \
             patch("modules.resize._get_pyvips", return_value=None), \
             patch("modules.resize.get_image_dimensions", return_value=(200, 100)), \
             patch("modules.resize.run_command", side_effect=fake_magick) as mock_run:
            _, ok2, err2, _ = resize.resize_single_file(src, method="1", scale_val=50.0, target_aspect="5")
        self.assertTrue(ok2, err2)
        self.assertEqual(mock_run.call_args[0][0][0], "magick")


if __name__ == "__main__":
    unittest.main()
