import subprocess
import sys


def main():
    subprocess.run(
        [
            sys.executable, "-m", "PyInstaller",
            "--onefile", "--windowed",
            "--name", "DCIJudge.com Local Edition",
            "--add-data", "model;model",
            "--add-data", "scaler;scaler",
            "--collect-all", "librosa",
            "--hidden-import=librosa",
            "--icon=icon.ico",
            "your_app.py",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
