import io
import json
import plistlib
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from customs import desktop_shortcut, quick_action
from customs.check_deps import (
    MissingDependencyError,
    check_dependencies,
    ensure_dependencies,
    get_imagemagick_version,
    get_libreoffice_version,
    get_whisper_version,
    install_command,
)
from customs.reset import reset_convergent
from customs.uninstall import uninstall_convergent


class TestCheckDeps(unittest.TestCase):
    def test_get_imagemagick_version_parsing(self):
        sample_output = "Version: ImageMagick 7.1.1-29 Q16-HDRI x86_64 https://imagemagick.org"
        with patch("customs.check_deps.get_command_output", return_value=sample_output):
            self.assertEqual(get_imagemagick_version(), "7.1.1-29")

        with patch("customs.check_deps.get_command_output", return_value="ImageMagick installed"):
            self.assertEqual(get_imagemagick_version(), "Found")

        with patch("customs.check_deps.get_command_output", return_value=None):
            self.assertIsNone(get_imagemagick_version())

    def test_get_libreoffice_version_parsing(self):
        sample_output = "LibreOffice 24.2.0.3 420(Build:3)"
        with patch("shutil.which", return_value="/usr/bin/soffice"), \
             patch("customs.check_deps.get_command_output", return_value=sample_output):
            self.assertEqual(get_libreoffice_version(), "24.2.0.3")

    def test_get_whisper_version(self):
        with patch("shutil.which", side_effect=lambda x: "/usr/local/bin/whisper-cli" if x == "whisper-cli" else None):
            self.assertEqual(get_whisper_version(), "Found")

    def test_installed_tools_do_not_prompt_or_install(self):
        with patch("customs.check_deps.dependency_available", return_value=True), \
             patch("customs.check_deps.get_char") as prompt, \
             patch("customs.check_deps.subprocess.run") as run:
            self.assertTrue(ensure_dependencies(["ffmpeg"], interactive=True))
        prompt.assert_not_called()
        run.assert_not_called()

    def test_noninteractive_missing_tool_is_actionable(self):
        with patch("customs.check_deps.dependency_available", return_value=False), \
             patch("customs.check_deps.get_char") as prompt, \
             patch("customs.check_deps.subprocess.run") as run:
            with self.assertRaisesRegex(MissingDependencyError, "--install ffmpeg"):
                ensure_dependencies(["ffmpeg"])
        prompt.assert_not_called()
        run.assert_not_called()

    def test_declining_installation_does_not_run_installer(self):
        with patch("customs.check_deps.dependency_available", return_value=False), \
             patch("customs.check_deps.sys.stdin.isatty", return_value=True), \
             patch("customs.check_deps.install_command", return_value=["brew", "install", "ffmpeg"]), \
             patch("customs.check_deps.get_char", return_value="n"), \
             patch("customs.check_deps.subprocess.run") as run:
            self.assertFalse(ensure_dependencies(["ffmpeg"], interactive=True))
        run.assert_not_called()

    def test_opt_in_install_is_deduplicated_verified_and_noninteractive(self):
        with patch("customs.check_deps.dependency_available", side_effect=[False, True]) as probe, \
             patch("customs.check_deps.install_command", return_value=["brew", "install", "ffmpeg"]), \
             patch("customs.check_deps.get_char") as prompt, \
             patch("customs.check_deps.subprocess.run", return_value=MagicMock(returncode=0)) as run:
            self.assertTrue(ensure_dependencies(["ffmpeg", "ffmpeg"], install=True))
        self.assertEqual(probe.call_count, 2)
        prompt.assert_not_called()
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["stdin"], subprocess.DEVNULL)
        self.assertIs(run.call_args.kwargs["stdout"], sys.stderr)

    def test_failed_install_never_reports_ready(self):
        with patch("customs.check_deps.dependency_available", return_value=False), \
             patch("customs.check_deps.install_command", return_value=["brew", "install", "ffmpeg"]), \
             patch("customs.check_deps.subprocess.run", return_value=MagicMock(returncode=1)):
            with self.assertRaisesRegex(MissingDependencyError, "Could not install"):
                ensure_dependencies(["ffmpeg"], install=True)

    def test_conversion_dependencies_follow_selected_operation(self):
        from convergent import Converter

        conv = Converter()
        with patch("convergent.ensure_dependencies", return_value=True) as ensure, \
             patch("modules.image.shutil.which", return_value=None):
            conv.prepare_conversion(["PNG"], "PDF")
            self.assertEqual(ensure.call_args.args[0], ["imagemagick"])
            conv.prepare_conversion(["MP4"], "MP3")
            self.assertEqual(ensure.call_args.args[0], ["ffmpeg"])
            conv.prepare_conversion(["MD"], "PDF")
            self.assertEqual(ensure.call_args.args[0], ["pandoc", "typst"])

    def test_native_image_conversion_needs_no_installation(self):
        from modules.image import required_dependencies

        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.macos_image.is_available", return_value=True), \
             patch("modules.image.shutil.which", return_value="/usr/bin/sips"):
            self.assertEqual(required_dependencies("PNG", "JPG"), [])
            self.assertEqual(required_dependencies("PNG", "HEIC"), [])
            self.assertEqual(required_dependencies("PNG", "JPG", strip_metadata=True), [])
            self.assertEqual(required_dependencies("PNG", "PDF"), [])
            self.assertEqual(required_dependencies("PNG", "PDF", strip_metadata=True), ["imagemagick"])

        with patch("modules.image.sys.platform", "darwin"), \
             patch("modules.image.macos_image.is_available", return_value=False), \
             patch("modules.image.shutil.which", return_value="/usr/bin/sips"):
            self.assertEqual(required_dependencies("PNG", "JPG"), [])
            self.assertEqual(required_dependencies("PNG", "PDF"), [])
            self.assertEqual(required_dependencies("PNG", "JPG", strip_metadata=True), ["imagemagick"])

    def test_missing_model_never_downloads_without_consent(self):
        from modules.stt import prepare_model

        with patch("modules.stt.get_model_path", side_effect=FileNotFoundError) as model:
            with self.assertRaisesRegex(MissingDependencyError, "--install-deps"):
                prepare_model("tiny")
        model.assert_called_once_with("tiny", auto_download=False)

    def test_first_use_model_download_runs_before_conversion(self):
        from modules.stt import prepare_model

        with patch("modules.stt.get_model_path", side_effect=[FileNotFoundError(), Path("model.bin")]) as model:
            self.assertTrue(prepare_model("tiny", install=True))
        self.assertEqual([c.kwargs["auto_download"] for c in model.call_args_list], [False, True])

    def test_unattended_linux_install_never_requests_sudo_password(self):
        with patch("customs.check_deps.sys.platform", "linux"), \
             patch("customs.check_deps.os.geteuid", return_value=1000), \
             patch("customs.check_deps.shutil.which", side_effect=lambda name: "/usr/bin/apt" if name == "apt" else None):
            self.assertEqual(install_command("ffmpeg"), ["sudo", "-n", "/usr/bin/apt", "install", "-y", "ffmpeg"])
            self.assertIsNone(install_command("whisper"))

    def test_missing_tools_do_not_block_dependency_status(self):
        with patch("customs.check_deps.dependency_available", return_value=False):
            check_dependencies()


class TestReset(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.home = self.root / "home"
        self.repo = self.root / "repo"
        self.sys_tmp = self.root / "tmp"
        self.home.mkdir()
        self.repo.mkdir()
        self.sys_tmp.mkdir()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _populate_convergent_state(self):
        for name in (
            ".convergent_cache.sqlite",
            ".convergent_cache.sqlite-wal",
            ".convergent_cache.sqlite-shm",
            ".convergent_cache.db",
        ):
            (self.home / name).write_text("db")
        (self.sys_tmp / ".convergent_cache.sqlite").write_text("tmpdb")

        (self.home / ".convergent_hwcache.json").write_text("{}")
        (self.home / ".convergent_shortcuts.json").write_text('{"S": {}}')
        (self.home / ".convergent_failed.json").write_text("{}")

        (self.home / ".convergent" / "tmp").mkdir(parents=True)
        (self.home / ".convergent" / "tmp" / "work.tmp").write_text("x")
        (self.home / ".cache" / "convergent" / "models").mkdir(parents=True)
        (self.home / ".cache" / "convergent" / "models" / "ggml-base.bin").write_bytes(b"model")

        (self.sys_tmp / "convergent_tmp").mkdir()
        (self.sys_tmp / "convergent_tmp" / "a.txt").write_text("a")
        (self.sys_tmp / "convergent_pdf_ocr_123").mkdir()
        (self.sys_tmp / "sample_ocr_tmp.png").write_bytes(b"png")
        (self.sys_tmp / "convergent-qa-abc.command").write_text("#!/bin/bash\n")
        (self.repo / ".convergent_tmp").mkdir()

        (self.repo / "customs" / "__pycache__").mkdir(parents=True)
        (self.repo / "customs" / "__pycache__" / "x.pyc").write_bytes(b"pyc")
        (self.repo / ".git" / "__pycache__").mkdir(parents=True)

        services = self.home / "Library" / "Services"
        services.mkdir(parents=True)
        (services / "Convergent: JPG.workflow" / "Contents").mkdir(parents=True)

        custom_wf = services / "Custom Action.workflow" / "Contents"
        custom_wf.mkdir(parents=True)
        with open(custom_wf / "document.wflow", "wb") as f:
            plistlib.dump(
                {
                    "actions": [
                        {
                            "action": {
                                "ActionParameters": {
                                    "COMMAND_STRING": f'CONVERGENT_DIR="{self.repo}"\npython3 convergent.py --shortcut S'
                                }
                            }
                        }
                    ]
                },
                f,
            )

        other_wf = services / "Other App.workflow" / "Contents"
        other_wf.mkdir(parents=True)
        with open(other_wf / "document.wflow", "wb") as f:
            plistlib.dump({"actions": []}, f)

        desktop = self.home / "Desktop"
        desktop.mkdir()
        (desktop / "Convergent.command").write_text(f'#!/bin/bash\ncd "{self.repo.resolve()}"\nmake start\n')
        (desktop / "Unrelated.command").write_text("#!/bin/bash\necho hi\n")

        (self.home / ".bashrc").write_text("export PATH=$PATH")
        (self.sys_tmp / "other_file.txt").write_text("keep")

    def test_cancel_preserves_all_files(self):
        self._populate_convergent_state()
        buf = io.StringIO()
        with redirect_stdout(buf):
            removed, errors = reset_convergent(
                yes=False,
                home=self.home,
                repo=self.repo,
                temp_dir=self.sys_tmp,
                input_fn=lambda _: "n",
                refresh_services=False,
            )

        self.assertEqual(removed, [])
        self.assertEqual(errors, [])
        self.assertIn("Reset cancelled.", buf.getvalue())
        self.assertTrue((self.home / ".convergent_shortcuts.json").exists())
        self.assertTrue((self.home / ".convergent_cache.sqlite").exists())
        self.assertTrue((self.home / ".cache" / "convergent" / "models" / "ggml-base.bin").exists())

    def test_yes_deletes_only_convergent_state_and_refreshes_services(self):
        self._populate_convergent_state()
        buf = io.StringIO()
        with patch("customs.reset.refresh_macos_services") as mock_refresh:
            with redirect_stdout(buf):
                removed, errors = reset_convergent(
                    yes=True,
                    home=self.home,
                    repo=self.repo,
                    temp_dir=self.sys_tmp,
                    refresh_services=True,
                )

        self.assertEqual(errors, [])
        self.assertGreater(len(removed), 0)
        mock_refresh.assert_called_once()

        self.assertFalse((self.home / ".convergent_cache.sqlite").exists())
        self.assertFalse((self.home / ".convergent_cache.sqlite-wal").exists())
        self.assertFalse((self.home / ".convergent_cache.db").exists())
        self.assertFalse((self.sys_tmp / ".convergent_cache.sqlite").exists())
        self.assertFalse((self.home / ".convergent_hwcache.json").exists())
        self.assertFalse((self.home / ".convergent_shortcuts.json").exists())
        self.assertFalse((self.home / ".convergent_failed.json").exists())
        self.assertFalse((self.home / ".convergent").exists())
        self.assertFalse((self.home / ".cache" / "convergent").exists())
        self.assertFalse((self.sys_tmp / "convergent_tmp").exists())
        self.assertFalse((self.sys_tmp / "convergent_pdf_ocr_123").exists())
        self.assertFalse((self.sys_tmp / "sample_ocr_tmp.png").exists())
        self.assertFalse((self.sys_tmp / "convergent-qa-abc.command").exists())
        self.assertFalse((self.repo / ".convergent_tmp").exists())
        self.assertFalse((self.repo / "customs" / "__pycache__").exists())
        self.assertFalse((self.home / "Library" / "Services" / "Convergent: JPG.workflow").exists())
        self.assertFalse((self.home / "Library" / "Services" / "Custom Action.workflow").exists())
        self.assertFalse((self.home / "Desktop" / "Convergent.command").exists())

        self.assertTrue((self.home / ".bashrc").exists())
        self.assertTrue((self.sys_tmp / "other_file.txt").exists())
        self.assertTrue((self.home / "Library" / "Services" / "Other App.workflow").exists())
        self.assertTrue((self.home / "Desktop" / "Unrelated.command").exists())
        self.assertTrue((self.repo / ".git" / "__pycache__").exists())

    def test_already_clean_reports_clean_state(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            removed, errors = reset_convergent(
                yes=True,
                home=self.home,
                repo=self.repo,
                temp_dir=self.sys_tmp,
                refresh_services=False,
            )
        self.assertEqual(removed, [])
        self.assertEqual(errors, [])
        self.assertIn("already in a clean factory state", buf.getvalue())


class TestDesktopShortcutQuickActionAndUninstall(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.home = self.root / "home"
        self.repo = self.root / "repo"
        self.sys_tmp = self.root / "tmp"
        self.home.mkdir()
        self.repo.mkdir()
        self.sys_tmp.mkdir()
        (self.repo / "convergent.py").write_text("# convergent\n")
        (self.home / "Desktop").mkdir()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_desktop_shortcut_add_and_delete_menu(self):
        tracker = self.home / ".convergent_launchers.json"
        inputs = iter(["", "MyConv"])
        desktop_shortcut.interactive_menu(
            repo=self.repo,
            home=self.home,
            launchers_file=tracker,
            char_fn=lambda _: "+",
            input_fn=lambda _: next(inputs),
        )

        created = self.home / "Desktop" / "MyConv.command"
        self.assertTrue(created.exists())
        self.assertTrue(bool(created.stat().st_mode & stat.S_IXUSR))
        self.assertIn(f'cd "{self.repo.resolve()}"', created.read_text())

        unrelated = self.home / "Desktop" / "KeepMe.command"
        unrelated.write_text("#!/bin/bash\necho keep\n")

        desktop_shortcut.interactive_menu(
            repo=self.repo,
            home=self.home,
            launchers_file=tracker,
            char_fn=lambda _: "-",
            input_fn=lambda _: "1",
        )
        self.assertFalse(created.exists())
        self.assertTrue(unrelated.exists())
        self.assertFalse(tracker.exists())

    def test_quick_action_add_and_delete_menu(self):
        services = self.home / "Library" / "Services"
        services.mkdir(parents=True)
        shortcuts_file = self.home / ".convergent_shortcuts.json"
        shortcuts_file.write_text(json.dumps({"S": {"title": "Audio to MP3"}}))

        other_wf = services / "Other App.workflow" / "Contents"
        other_wf.mkdir(parents=True)
        with open(other_wf / "document.wflow", "wb") as f:
            plistlib.dump({"actions": []}, f)

        with patch("customs.quick_action.register_service") as mock_reg:
            quick_action.interactive_menu(
                repo=self.repo,
                services_dir=services,
                shortcuts_file=shortcuts_file,
                char_fn=lambda _: "+",
                input_fn=lambda _: "S",
            )
            mock_reg.assert_called_once()

        wf_path = services / "Convergent: Audio to MP3.workflow"
        self.assertTrue(wf_path.is_dir())

        with patch("customs.quick_action.register_service") as mock_reg:
            quick_action.interactive_menu(
                repo=self.repo,
                services_dir=services,
                shortcuts_file=shortcuts_file,
                char_fn=lambda _: "-",
                input_fn=lambda _: "1",
            )
            mock_reg.assert_called_once()

        self.assertFalse(wf_path.exists())
        self.assertTrue((services / "Other App.workflow").exists())

    def test_quick_action_delete_handles_oserror(self):
        services_dir = self.root / "Services"
        wf = services_dir / "Convergent_Test.workflow"
        wf.mkdir(parents=True)

        with patch("customs.quick_action.discover_quick_actions", return_value=[wf]), \
             patch("shutil.rmtree", side_effect=PermissionError("locked")):
            res = quick_action.delete_quick_action(services_dir=services_dir, input_fn=lambda _: "1")

        self.assertIsNone(res)

    def test_uninstall_cancel_and_confirm_output(self):
        (self.home / ".convergent_shortcuts.json").write_text("{}")
        (self.home / ".convergent_cache.sqlite").write_text("db")
        custom_dir = self.root / "custom_dir"
        desktop_shortcut.create_desktop_shortcut(
            repo=self.repo,
            dest_dir=custom_dir,
            name="CustomConv",
            launchers_file=self.home / ".convergent_launchers.json",
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            removed, errors = uninstall_convergent(
                yes=False,
                home=self.home,
                repo=self.repo,
                temp_dir=self.sys_tmp,
                input_fn=lambda _: "n",
                refresh_services=False,
            )
        self.assertEqual(removed, [])
        self.assertEqual(errors, [])
        self.assertIn("Uninstall cancelled.", buf.getvalue())
        self.assertTrue((custom_dir / "CustomConv.command").exists())

        buf = io.StringIO()
        with redirect_stdout(buf):
            removed, errors = uninstall_convergent(
                yes=True,
                home=self.home,
                repo=self.repo,
                temp_dir=self.sys_tmp,
                refresh_services=False,
            )
        out = buf.getvalue()
        self.assertEqual(errors, [])
        self.assertGreater(len(removed), 0)
        self.assertFalse((self.home / ".convergent_shortcuts.json").exists())
        self.assertFalse((self.home / ".convergent_cache.sqlite").exists())
        self.assertFalse((self.home / ".convergent_launchers.json").exists())
        self.assertFalse((custom_dir / "CustomConv.command").exists())
        self.assertIn("Now run the following commands:\ncd ..\n", out)
        self.assertIn(f'rm -rf "{self.repo.resolve()}"', out)
        self.assertIn("pip uninstall -y rich mcp", out)
        self.assertIn("brew uninstall <package_name>", out)


if __name__ == "__main__":
    unittest.main()
