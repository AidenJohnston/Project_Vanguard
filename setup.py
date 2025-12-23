import PyInstaller.__main__
import os

#thank you old stackoverflow post, very cool

os.system('pyinstaller --onefile --windowed --name "DCIJudge.com Local Edition" '
          '--add-data "model;model" '
          '--add-data "scaler;scaler" '
          '--collect-all librosa '
          '--hidden-import=librosa '
          '--icon=icon.ico '
          'your_app.py')