import subprocess
import sys

from desktop_resources import MODEL_RESOURCE, RESOURCE_ROOT, SCALER_RESOURCE

APP_NAME = "DCIJudge.com Local Edition"
APP_SCRIPT = RESOURCE_ROOT / "your_app.py"
APP_ICON = RESOURCE_ROOT / "frontend" / "app" / "favicon.ico"


def validate_inputs(paths):
    problems = []
    for path in paths:
        try:
            if not path.is_file():
                problems.append(f"{path} is missing or is not a regular file")
                continue
            with path.open("rb") as resource:
                if not resource.read(1):
                    problems.append(f"{path} is empty")
        except OSError as error:
            problems.append(f"{path} could not be read ({error})")

    if problems:
        details = "\n".join(f"  - {problem}" for problem in problems)
        raise SystemExit(
            f"Cannot build {APP_NAME}. Check the build inputs:\n{details}\n"
            "Verify these tracked files against a clean checkout before rebuilding."
        )


def main():
    resources = (MODEL_RESOURCE, SCALER_RESOURCE)
    validate_inputs([APP_SCRIPT, APP_ICON, *(RESOURCE_ROOT / path for path in resources)])

    command = [
        sys.executable, "-m", "PyInstaller",
        "--onefile", "--windowed",
        "--name", APP_NAME,
        "--collect-all", "librosa",
        "--hidden-import=librosa",
        "--icon", str(APP_ICON),
    ]
    for resource in resources:
        command.extend([
            "--add-data",
            f"{RESOURCE_ROOT / resource}:{resource.parent.as_posix()}",
        ])
    command.append(str(APP_SCRIPT))

    try:
        subprocess.run(command, cwd=RESOURCE_ROOT, check=True)
    except subprocess.CalledProcessError as error:
        print(
            f"PyInstaller failed with exit code {error.returncode}. See its output above.",
            file=sys.stderr,
        )
        raise SystemExit(error.returncode) from error


if __name__ == "__main__":
    main()
