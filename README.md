# Project_Vanguard
The source code for DCIJudge.com, the first AI DCI Judge.

An end-to-end neural network pipeline for predicting DCI music scores from
YouTube links using yt-dlp (video downloading), Librosa (feature extraction),
TensorFlow (model inference), Flask backend, and React/TypeScript frontend. Hosted publicly via
Render + personal server

Development Process Video
https://youtu.be/l8ll9kAReVw 

Public Deployment: 
https://www.dcijudge.com/

i'm not a good developer yet, just tell me if some of this is terrible


# UPDATE 12/22/2025
As I was putting together my maker portfolio for college apps I realized that half of the issues
I was facing could've been solved by just turning this website into a local application. So I did that,
now you just download the latest .exe and the world's your oyster. 

[**Download DCIJudge.com Local Edition**](https://github.com/AidenJohnston/Project_Vanguard/releases/download/Local/DCIJudge.com.Local.Edition.exe)

Just an FYI, dcijudge.com no longer is connected to any computing power/server, I hated the idea
of opening a port on my own network so the only way now is to click 2 buttons to get there yourself.
Also this project doesn't have to deal with FFmpeg anymore. 

## Build the Windows Local Edition

From a clean checkout on Windows, run these commands in PowerShell from the
repository root. Use 64-bit Python 3.12 with Tcl/Tk installed.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "pyinstaller>=6,<7" "scikit-learn==1.6.1"
.\.venv\Scripts\python.exe setup.py
```

The executable is written to `dist/DCIJudge.com Local Edition.exe`. You can
also run `setup.py` by absolute path from another directory. The build still
writes to the checkout's `dist` directory and bundles the tracked model and
scaler. The scikit-learn version matches the version used to save the scaler.
The build uses `frontend/app/favicon.ico` as the executable icon.

To start the desktop app from source, run
`.\.venv\Scripts\python.exe your_app.py` from the checkout, or pass the
absolute path to `your_app.py`. The checked-in model and scaler load at startup,
but their input format is incompatible with the desktop scoring pipeline.
Launching the executable verifies startup only.

Run the packaging regression tests with
`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.

