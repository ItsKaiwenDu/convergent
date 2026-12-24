import io
import json
import stat
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from customs import npu as npu_mod
from customs.reset import collect_reset_targets, reset_convergent
from modules import macos_vision, ocr, stt


class TestNpuConfig(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)
        self.config_file = self.dir_path / ".convergent_config.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_is_apple_silicon(self):
        with patch("customs.npu.sys.platform", "darwin"), patch("customs.npu.platform.machine", return_value="arm64"):
            self.assertTrue(npu_mod.is_apple_silicon())
        with patch("customs.npu.sys.platform", "darwin"), patch("customs.npu.platform.machine", return_value="x86_64"):
            self.assertFalse(npu_mod.is_apple_silicon())
        with patch("customs.npu.sys.platform", "linux"), patch("customs.npu.platform.machine", return_value="aarch64"):
            self.assertFalse(npu_mod.is_apple_silicon())

    def test_default_off_and_corrupt_config(self):
        with patch("customs.npu.is_apple_silicon", return_value=True):
            self.assertFalse(npu_mod.get_npu_enabled(self.config_file))
            self.config_file.write_text("{not-json", encoding="utf-8")
            self.assertFalse(npu_mod.get_npu_enabled(self.config_file))

    def test_set_and_preserve_other_keys(self):
        self.config_file.write_text(json.dumps({"other_key": 42}), encoding="utf-8")
        with patch("customs.npu.is_apple_silicon", return_value=True):
            npu_mod.set_npu_enabled(True, self.config_file)
            self.assertTrue(npu_mod.get_npu_enabled(self.config_file))
            data = json.loads(self.config_file.read_text(encoding="utf-8"))
            self.assertEqual(data, {"npu": True, "other_key": 42})

            npu_mod.set_npu_enabled(False, self.config_file)
            self.assertFalse(npu_mod.get_npu_enabled(self.config_file))
            data = json.loads(self.config_file.read_text(encoding="utf-8"))
            self.assertEqual(data, {"npu": False, "other_key": 42})

    def test_disabled_off_apple_silicon(self):
        self.config_file.write_text(json.dumps({"npu": True}), encoding="utf-8")
        with patch("customs.npu.is_apple_silicon", return_value=False):
            self.assertFalse(npu_mod.get_npu_enabled(self.config_file))
            with self.assertRaises(RuntimeError):
                npu_mod.set_npu_enabled(True, self.config_file)

    def test_binary_supports_coreml(self):
        build_dir = self.dir_path / "whisper-coreml"
        bin_path = build_dir / "build" / "bin" / "whisper-cli"
        bin_path.parent.mkdir(parents=True)
        bin_path.write_bytes(b"#!/bin/sh\n")
        bin_path.chmod(0o755)
        marker = build_dir / ".coreml_enabled"

        with patch("customs.npu.COREML_WHISPER_BIN", bin_path), \
             patch("customs.npu.COREML_MARKER_FILE", marker), \
             patch("customs.npu._linked_against_coreml", return_value=False):
            self.assertFalse(npu_mod.binary_supports_coreml(bin_path))
            marker.write_text("v1.9.6\n", encoding="utf-8")
            self.assertTrue(npu_mod.binary_supports_coreml(bin_path))

        other_bin = self.dir_path / "other-whisper"
        other_bin.write_bytes(b"#!/bin/sh\n")
        other_bin.chmod(0o755)
        with patch("customs.npu._linked_against_coreml", return_value=True):
            self.assertTrue(npu_mod.binary_supports_coreml(other_bin))

        # whisper.cpp v1.9+ links CoreML into sibling build/bin/libwhisper.coreml.dylib
        v19_dir = self.dir_path / "v19" / "build" / "bin"
        v19_dir.mkdir(parents=True)
        v19_bin = v19_dir / "whisper-cli"
        v19_bin.write_bytes(b"#!/bin/sh\n")
        v19_bin.chmod(0o755)
        v19_coreml = v19_dir / "libwhisper.coreml.dylib"
        v19_coreml.write_bytes(b"dylib")
        with patch("customs.npu.COREML_MARKER_FILE", self.dir_path / "no_marker"), \
             patch("customs.npu._linked_against_coreml", side_effect=lambda p: p == v19_coreml):
            self.assertTrue(npu_mod.binary_supports_coreml(v19_bin))

    def test_cli_on_off_status_and_invalid(self):
        out = io.StringIO()
        err = io.StringIO()
        with patch("customs.npu.CONFIG_FILE", self.config_file), \
             patch("customs.npu.is_apple_silicon", return_value=True), \
             patch("customs.npu.find_coreml_whisper_binary", return_value=None), \
             patch("customs.npu.check_coreml_build_prereqs", return_value=["cmake"]), \
             redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(npu_mod.main(["status"]), 0)
            self.assertIn("OFF", out.getvalue())

            out.seek(0)
            out.truncate()
            self.assertEqual(npu_mod.main(["on"]), 0)
            self.assertIn("ON", out.getvalue())
            self.assertTrue(npu_mod.get_npu_enabled(self.config_file))

            out.seek(0)
            out.truncate()
            self.assertEqual(npu_mod.main(["off"]), 0)
            self.assertIn("OFF", out.getvalue())
            self.assertFalse(npu_mod.get_npu_enabled(self.config_file))

            self.assertEqual(npu_mod.main(["bogus"]), 1)
            self.assertIn("Invalid argument", err.getvalue())

    def test_reset_collects_config_and_coreml_whisper_dir(self):
        home = self.dir_path / "home"
        repo = self.dir_path / "repo"
        sys_tmp = self.dir_path / "tmp"
        home.mkdir()
        repo.mkdir()
        sys_tmp.mkdir()
        cfg = home / ".convergent_config.json"
        cfg.write_text('{"npu": true}', encoding="utf-8")
        coreml_dir = home / ".local" / "share" / "convergent" / "whisper-coreml"
        coreml_dir.mkdir(parents=True)
        (coreml_dir / "marker").write_text("x", encoding="utf-8")

        targets = {t.path for t in collect_reset_targets(home=home, repo=repo, temp_dir=sys_tmp)}
        self.assertIn(cfg, targets)
        self.assertIn(coreml_dir, targets)

        with redirect_stdout(io.StringIO()):
            _, errors = reset_convergent(
                yes=True, home=home, repo=repo, temp_dir=sys_tmp, refresh_services=False
            )
        self.assertEqual(errors, [])
        self.assertFalse(cfg.exists())
        self.assertFalse(coreml_dir.exists())


class TestMacosVisionBridge(unittest.TestCase):
    def test_has_macos_vision_is_plain_bool(self):
        self.assertIsInstance(ocr.HAS_MACOS_VISION, bool)
        if sys.platform == "darwin":
            self.assertTrue(ocr.HAS_MACOS_VISION)

    def test_ocr_macos_native_passes_npu_preference(self):
        sample = Path("/tmp/fake.png")
        with patch("modules.ocr.HAS_MACOS_VISION", True), \
             patch("modules.ocr.macos_vision.is_available", return_value=True), \
             patch("modules.ocr.macos_vision.recognize_text", return_value="hello") as mock_rec, \
             patch("customs.npu.get_npu_enabled", return_value=True):
            result = ocr._ocr_macos_native(sample)
        self.assertEqual(result, "hello")
        mock_rec.assert_called_once_with(sample, accurate=True, prefer_ane=True)

        with patch("modules.ocr.HAS_MACOS_VISION", True), \
             patch("modules.ocr.macos_vision.is_available", return_value=True), \
             patch("modules.ocr.macos_vision.recognize_text", return_value="world") as mock_rec, \
             patch("customs.npu.get_npu_enabled", return_value=False):
            result = ocr._ocr_macos_native(sample)
        self.assertEqual(result, "world")
        mock_rec.assert_called_once_with(sample, accurate=True, prefer_ane=False)

    @unittest.skipUnless(sys.platform == "darwin" and macos_vision.is_available(), "macOS Vision unavailable")
    def test_real_ctypes_vision_ocr(self):
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            self.skipTest("Pillow unavailable")

        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "ocr_sample.png"
            img = Image.new("RGB", (900, 220), "white")
            draw = ImageDraw.Draw(img)
            font = None
            for font_path in (
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
            ):
                if Path(font_path).exists():
                    font = ImageFont.truetype(font_path, 56)
                    break
            if font is None:
                font = ImageFont.load_default()
            draw.text((40, 70), "CONVERGENT 2026", fill="black", font=font)
            img.save(img_path)

            text_default = macos_vision.recognize_text(img_path, accurate=True, prefer_ane=False)
            text_ane = macos_vision.recognize_text(img_path, accurate=True, prefer_ane=True)
            self.assertIn("CONVERGENT", text_default.upper())
            self.assertIn("CONVERGENT", text_ane.upper())


class TestSttCoremlNpu(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _make_encoder_dir(self, model_path: Path) -> Path:
        enc = model_path.parent / f"{model_path.stem}-encoder.mlmodelc"
        enc.mkdir(parents=True, exist_ok=True)
        (enc / "coremldata.bin").write_bytes(b"data")
        return enc

    def test_safe_extract_zip_accepts_normal_and_rejects_traversal_and_symlink(self):
        good_zip = self.dir_path / "good.zip"
        with zipfile.ZipFile(good_zip, "w") as zf:
            zf.writestr("ggml-base-encoder.mlmodelc/coremldata.bin", b"ok")
        dest = self.dir_path / "out_good"
        dest.mkdir()
        stt._safe_extract_zip(good_zip, dest)
        self.assertTrue((dest / "ggml-base-encoder.mlmodelc" / "coremldata.bin").exists())

        bad_zip = self.dir_path / "bad.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../escape.txt", b"boom")
        dest_bad = self.dir_path / "out_bad"
        dest_bad.mkdir()
        with self.assertRaises(RuntimeError):
            stt._safe_extract_zip(bad_zip, dest_bad)

        sym_zip = self.dir_path / "sym.zip"
        with zipfile.ZipFile(sym_zip, "w") as zf:
            info = zipfile.ZipInfo("link")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
        dest_sym = self.dir_path / "out_sym"
        dest_sym.mkdir()
        with self.assertRaises(RuntimeError):
            stt._safe_extract_zip(sym_zip, dest_sym)

    def test_npu_off_ignores_coreml_binary(self):
        audio = self.dir_path / "clip.wav"
        audio.write_bytes(b"RIFF" + b"\x00" * 36)
        model_path = self.dir_path / "ggml-base.bin"
        model_path.write_bytes(b"model")
        self._make_encoder_dir(model_path)
        cmds = []

        def fake_run(cmd, cwd=None):
            cmds.append(cmd)
            Path(cmd[cmd.index("-of") + 1] + ".txt").write_text("Metal text", encoding="utf-8")
            return True, ""

        with patch("modules.stt.npu_config.get_npu_enabled", return_value=False), \
             patch("modules.stt.npu_config.find_coreml_whisper_binary", return_value="/coreml/whisper-cli"), \
             patch("modules.stt.find_whisper_binary", return_value="/metal/whisper-cli"), \
             patch("modules.stt.extract_audio_for_stt", return_value=audio), \
             patch("modules.stt.get_model_path", return_value=model_path), \
             patch("modules.stt.run_command", side_effect=fake_run):
            ok, err = stt.convert_audio_to_text(audio, "TXT", model="base")

        self.assertTrue(ok, err)
        self.assertEqual(cmds[0][0], "/metal/whisper-cli")

    def test_npu_on_uses_coreml_when_binary_and_encoder_present(self):
        audio = self.dir_path / "clip.wav"
        audio.write_bytes(b"RIFF" + b"\x00" * 36)
        model_path = self.dir_path / "ggml-base.bin"
        model_path.write_bytes(b"model")
        self._make_encoder_dir(model_path)
        cmds = []

        def fake_run(cmd, cwd=None):
            cmds.append(cmd)
            Path(cmd[cmd.index("-of") + 1] + ".txt").write_text("ANE text", encoding="utf-8")
            return True, ""

        with patch("modules.stt.npu_config.get_npu_enabled", return_value=True), \
             patch("modules.stt.npu_config.find_coreml_whisper_binary", return_value="/coreml/whisper-cli"), \
             patch("modules.stt.find_whisper_binary", return_value="/metal/whisper-cli"), \
             patch("modules.stt.extract_audio_for_stt", return_value=audio), \
             patch("modules.stt.get_model_path", return_value=model_path), \
             patch("modules.stt.run_command", side_effect=fake_run):
            ok, err = stt.convert_audio_to_text(audio, "TXT", model="base")

        self.assertTrue(ok, err)
        self.assertEqual(len(cmds), 1)
        self.assertEqual(cmds[0][0], "/coreml/whisper-cli")
        self.assertEqual((self.dir_path / "clip.txt").read_text(encoding="utf-8"), "ANE text")

    def test_npu_on_falls_back_to_metal_when_encoder_missing(self):
        audio = self.dir_path / "clip.wav"
        audio.write_bytes(b"RIFF" + b"\x00" * 36)
        model_path = self.dir_path / "ggml-base.bin"
        model_path.write_bytes(b"model")
        cmds = []

        def fake_run(cmd, cwd=None):
            cmds.append(cmd)
            Path(cmd[cmd.index("-of") + 1] + ".txt").write_text("Metal fallback", encoding="utf-8")
            return True, ""

        with patch("modules.stt.npu_config.get_npu_enabled", return_value=True), \
             patch("modules.stt.npu_config.find_coreml_whisper_binary", return_value="/coreml/whisper-cli"), \
             patch("modules.stt.find_whisper_binary", return_value="/metal/whisper-cli"), \
             patch("modules.stt.extract_audio_for_stt", return_value=audio), \
             patch("modules.stt.get_model_path", return_value=model_path), \
             patch("modules.stt.run_command", side_effect=fake_run):
            ok, err = stt.convert_audio_to_text(audio, "TXT", model="base")

        self.assertTrue(ok, err)
        self.assertEqual(cmds[0][0], "/metal/whisper-cli")

    def test_npu_on_coreml_failure_falls_back_to_metal_then_cpu(self):
        audio = self.dir_path / "clip.wav"
        audio.write_bytes(b"RIFF" + b"\x00" * 36)
        model_path = self.dir_path / "ggml-base.bin"
        model_path.write_bytes(b"model")
        self._make_encoder_dir(model_path)
        cmds = []

        def fake_run_metal_ok(cmd, cwd=None):
            cmds.append(cmd)
            if cmd[0] == "/coreml/whisper-cli":
                return False, "coreml ANE compile failed"
            Path(cmd[cmd.index("-of") + 1] + ".txt").write_text("Metal recovered", encoding="utf-8")
            return True, ""

        with patch("modules.stt.npu_config.get_npu_enabled", return_value=True), \
             patch("modules.stt.npu_config.find_coreml_whisper_binary", return_value="/coreml/whisper-cli"), \
             patch("modules.stt.find_whisper_binary", return_value="/metal/whisper-cli"), \
             patch("modules.stt.extract_audio_for_stt", return_value=audio), \
             patch("modules.stt.get_model_path", return_value=model_path), \
             patch("modules.stt.run_command", side_effect=fake_run_metal_ok):
            ok, err = stt.convert_audio_to_text(audio, "TXT", model="base")

        self.assertTrue(ok, err)
        self.assertEqual([c[0] for c in cmds], ["/coreml/whisper-cli", "/metal/whisper-cli"])
        self.assertEqual((self.dir_path / "clip.txt").read_text(encoding="utf-8"), "Metal recovered")

        cmds.clear()

        def fake_run_cpu_fallback(cmd, cwd=None):
            cmds.append(cmd)
            if "-ng" not in cmd:
                if cmd[0] == "/coreml/whisper-cli":
                    return False, "coreml failed"
                return False, "ggml_metal error"
            Path(cmd[cmd.index("-of") + 1] + ".txt").write_text("CPU recovered", encoding="utf-8")
            return True, ""

        with patch("modules.stt.npu_config.get_npu_enabled", return_value=True), \
             patch("modules.stt.npu_config.find_coreml_whisper_binary", return_value="/coreml/whisper-cli"), \
             patch("modules.stt.find_whisper_binary", return_value="/metal/whisper-cli"), \
             patch("modules.stt.extract_audio_for_stt", return_value=audio), \
             patch("modules.stt.get_model_path", return_value=model_path), \
             patch("modules.stt.run_command", side_effect=fake_run_cpu_fallback):
            ok, err = stt.convert_audio_to_text(audio, "TXT", model="base")

        self.assertTrue(ok, err)
        self.assertEqual(len(cmds), 3)
        self.assertEqual(cmds[0][0], "/coreml/whisper-cli")
        self.assertEqual(cmds[1][0], "/metal/whisper-cli")
        self.assertEqual(cmds[2][0], "/metal/whisper-cli")
        self.assertIn("-ng", cmds[2])

    def test_prepare_model_only_fetches_coreml_encoder_when_npu_enabled(self):
        model_path = self.dir_path / "ggml-base.bin"
        model_path.write_bytes(b"model")

        with patch("modules.stt.get_model_path", return_value=model_path), \
             patch("modules.stt.npu_config.get_npu_enabled", return_value=False), \
             patch("modules.stt.get_coreml_encoder_path") as mock_enc:
            self.assertTrue(stt.prepare_model("base", interactive=False, install=True))
            mock_enc.assert_not_called()

        with patch("modules.stt.get_model_path", return_value=model_path), \
             patch("modules.stt.npu_config.get_npu_enabled", return_value=True), \
             patch("modules.stt.npu_config.find_coreml_whisper_binary", return_value="/coreml/whisper-cli"), \
             patch("modules.stt.get_coreml_encoder_path", side_effect=[None, RuntimeError("network down")]) as mock_enc, \
             redirect_stdout(io.StringIO()):
            self.assertTrue(stt.prepare_model("base", interactive=False, install=True))
            self.assertEqual(mock_enc.call_count, 2)


if __name__ == "__main__":
    unittest.main()
