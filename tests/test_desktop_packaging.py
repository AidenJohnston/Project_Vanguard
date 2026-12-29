import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[1]
MODEL = Path("backend/model/model.keras")
SCALER = Path("backend/scaler/scaler.pkl")
ICON = Path("frontend/app/favicon.ico")


class DesktopPackagingTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.other_directory = Path(workspace.name).resolve()
        self.checkout = self.other_directory / "checkout with spaces"
        self.checkout.mkdir()
        for filename in ("setup.py", "desktop_resources.py"):
            shutil.copyfile(CHECKOUT / filename, self.checkout / filename)
        for resource in (MODEL, SCALER, ICON, Path("your_app.py")):
            path = self.checkout / resource
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture\n")

        # Exercise the real CLI without installing PyInstaller or TensorFlow.
        pyinstaller = self.checkout / "PyInstaller"
        pyinstaller.mkdir()
        (pyinstaller / "__init__.py").touch()
        (pyinstaller / "__main__.py").write_text(
            "import json, os, sys\n"
            "print(json.dumps({'cwd': os.getcwd(), 'args': sys.argv[1:]}))\n"
            "raise SystemExit(int(os.environ['TEST_PYINSTALLER_EXIT_CODE']))\n",
            encoding="utf-8",
        )

    def build(self, cwd, exit_code=0):
        env = os.environ.copy()
        env["TEST_PYINSTALLER_EXIT_CODE"] = str(exit_code)
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run(
            [sys.executable, str(self.checkout / "setup.py")],
            cwd=cwd,
            env=env,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )

    def test_build_uses_same_inputs_from_different_working_directories(self):
        for cwd in (self.checkout, self.other_directory):
            with self.subTest(cwd=cwd):
                result = self.build(cwd)
                self.assertEqual(result.returncode, 0, result.stderr)
                invocation = json.loads(result.stdout)
                self.assertEqual(Path(invocation["cwd"]), self.checkout)
                args = invocation["args"]
                self.assertIn("--onefile", args)
                self.assertIn("--windowed", args)
                self.assertEqual(Path(args[args.index("--icon") + 1]), self.checkout / ICON)
                self.assertEqual(Path(args[-1]), self.checkout / "your_app.py")
                self.assertEqual(
                    [args[i + 1] for i, arg in enumerate(args) if arg == "--add-data"],
                    [f"{self.checkout / path}:{path.parent.as_posix()}" for path in (MODEL, SCALER)],
                )

    def test_runtime_uses_same_layout_in_checkout_and_extracted_bundle(self):
        bundle = self.other_directory / "_MEI fixture"
        bundle.mkdir()
        shutil.copyfile(self.checkout / "desktop_resources.py", bundle / "desktop_resources.py")
        for relative_path in (MODEL, SCALER):
            target = bundle / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.checkout / relative_path, target)

        for root in (self.checkout, bundle):
            with self.subTest(root=root):
                resources = runpy.run_path(str(root / "desktop_resources.py"))
                self.assertEqual(resources["RESOURCE_ROOT"], root)
                for name, expected_path in (("MODEL_RESOURCE", MODEL), ("SCALER_RESOURCE", SCALER)):
                    self.assertEqual(resources[name], expected_path)
                    self.assertTrue((resources["RESOURCE_ROOT"] / resources[name]).is_file())

    def test_missing_inputs_are_reported_before_starting_pyinstaller(self):
        for relative_path in (MODEL, SCALER, ICON):
            (self.checkout / relative_path).unlink()
        result = self.build(self.other_directory)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        for relative_path in (MODEL, SCALER, ICON):
            self.assertIn(str(self.checkout / relative_path), result.stderr)
        self.assertIn("clean checkout", result.stderr)

    def test_directory_and_empty_file_are_rejected(self):
        model = self.checkout / MODEL
        model.unlink()
        model.mkdir()
        scaler = self.checkout / SCALER
        scaler.write_bytes(b"")
        result = self.build(self.checkout)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(f"{model} is missing or is not a regular file", result.stderr)
        self.assertIn(f"{scaler} is empty", result.stderr)

    def test_pyinstaller_failure_preserves_exit_code(self):
        result = self.build(self.checkout, exit_code=17)
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertIn("PyInstaller failed with exit code 17", result.stderr)


if __name__ == "__main__":
    unittest.main()
