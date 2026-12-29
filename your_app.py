import os
import yt_dlp
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import RobustScaler
import logging
import shutil
import joblib
import time
import json

from desktop_resources import MODEL_RESOURCE, RESOURCE_ROOT, SCALER_RESOURCE

# configuring logging to try to write to a file and the terminal, but it doesn't work, that's why there's a terminal when you click on the exe
log_file = os.path.join(os.path.dirname(__file__), 'dci_judge.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),  #  writing to the file
        logging.StreamHandler()  # wriiting to the console
    ]
)
logger = logging.getLogger(__name__)
logger.info(f"Log file: {log_file}")


# Paths relative to this file (they're kinda useless once it turns into an .exe, but I just yoinked this logic from my old script)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR   = SCRIPT_DIR
UPLOAD_FOLDER  = os.path.join(BASE_DIR, 'uploads')
CHUNK_FOLDER   = os.path.join(BASE_DIR, 'chunks')
FEATURE_FOLDER = os.path.join(BASE_DIR, 'features')
MODEL_PATH = RESOURCE_ROOT / MODEL_RESOURCE
SCALER_PATH = RESOURCE_ROOT / SCALER_RESOURCE

# Ensure directories exist (again, useless after .exe but whatever)
for folder in [UPLOAD_FOLDER, CHUNK_FOLDER, FEATURE_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# Loading model & scaler
def _load_resources():
    global model, scaler
    logger.info(f"Looking for model at: {MODEL_PATH}")
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        logger.info("Model Successfully loaded")
    else:
        model = None
        logger.error("ERROR: Model file not found!")

    logger.info(f"Looking for scaler at: {SCALER_PATH}")
    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
        logger.info("Scaler Successfully loaded")
    else:
        scaler = None
        logger.error("ERROR: Scaler file not found!")

_load_resources()


#the main pipeline function with progress updates
def run_pipeline(youtube_url, progress_callback=None):
    def report(stage, progress):
        logger.info(f"{stage} ({progress}%)")
        if progress_callback:
            progress_callback(stage, progress)
    
    try:
        report("Downloading video...", 5)
        video_path = download_video(youtube_url)
        
        report("Converting to WAV...", 20)
        wav = convert_to_wav(video_path)
        
        report("Splitting into chunks...", 35)
        split_audio(wav)
        
        report("Extracting features... (this one takes the longest)", 50)
        process_chunks()
        
        report("Preparing sequence...", 65)
        df_seq = pd.read_csv(os.path.join(FEATURE_FOLDER, 'features_24.csv'))
        if df_seq.shape[0] >= 24:
            df_base = df_seq.iloc[:24].reset_index(drop=True)
        else:
            last = df_seq.iloc[-1]
            pad = pd.DataFrame([last] * (24 - df_seq.shape[0]))
            df_base = pd.concat([df_seq, pad], ignore_index=True)
        df_delta = df_base.diff().fillna(0)
        df_comb = pd.concat([df_base, df_delta], axis=1)
        
        report("Predicting score...", 85)
        seq = df_base.values.astype(np.float32)
        score = round(predict_score(seq), 3)
        
        report("Cleaning up...", 95)
        cleanup_folders()
        
        report("Complete!", 100)
        logger.info(f"Final score: {score}/30")
        return score
        
    except Exception as e:
        logger.exception("Pipeline failed")
        report(f"Error: {e}", 100)
        cleanup_folders()
        raise

# GUI wrapper for updating progress
def run_pipeline_gui(youtube_url, gui_callback):
    def progress_callback(stage, progress):
        gui_callback(stage, progress)
    
    return run_pipeline(youtube_url, progress_callback)



# Download function
def download_video(url):
    ydl_opts = {'format': 'bestaudio/best',
                'outtmpl': os.path.join(UPLOAD_FOLDER, '%(id)s.%(ext)s')}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info)

# Convert function, (found a way to get around using FFmpeg)
def convert_to_wav(path):
    try:
        logger.info(f"Loading audio from: {path}")
        
        # Load audio with librosa (works with any format)
        y, sr = librosa.load(path, sr=16000, mono=True)
        logger.info(f"Audio loaded. Duration: {len(y)/sr:.2f}s, Sample rate: {sr}Hz")
        
        # Export using soundfile (idk why I haven't heard about this library before)
        out = os.path.join(UPLOAD_FOLDER, 'audio.wav')
        logger.info(f"Writing to WAV: {out}")
        sf.write(out, y, sr)
        
        if not os.path.exists(out) or os.path.getsize(out) == 0:
            raise RuntimeError(f"Failed to create WAV file at {out}")
        
        logger.info(f"Successfully converted to WAV: {out} ({os.path.getsize(out)} bytes)")
        return out
    except Exception as e:
        logger.error(f"Error converting to WAV: {e}")
        raise

# Split into 30 second chunks
def split_audio(path):
    try:
        logger.info(f"Loading audio for splitting: {path}")
        y, sr = librosa.load(path, sr=16000, mono=True)
        chunk_duration_samples = 30 * sr  # 30 seconds at 16kHz
        chunk_count = 0
        
        logger.info(f"Total duration: {len(y)/sr:.2f}s, chunk size: {chunk_duration_samples} samples")
        
        for i in range(0, len(y), chunk_duration_samples):
            chunk = y[i:i+chunk_duration_samples]
            chunk_path = os.path.join(CHUNK_FOLDER, f'chunk_{chunk_count+1}.wav')
            sf.write(chunk_path, chunk, sr)
            chunk_count += 1
            logger.info(f"  Created chunk {chunk_count}: {chunk_path}")
        
        logger.info(f"Split audio into {chunk_count} chunks")
        if chunk_count == 0:
            raise RuntimeError("No chunks were created")
            
    except Exception as e:
        logger.error(f"Error splitting audio: {e}")
        raise

# Feature extraction function
def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, sr=16000)

        # 1. Tempo & Onset
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo = float(np.atleast_1d(tempo)[0])
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        beat_strength       = float(onset_env.mean())
        transient_strength  = float(onset_env.mean())  # same onset envelope

        # 2. Note density
        note_density = float(len(librosa.onset.onset_detect(y=y, sr=sr)) / (len(y)/sr))

        # 3. Time-domain
        zcr        = float(librosa.feature.zero_crossing_rate(y).mean())
        rms_vals   = librosa.feature.rms(y=y)[0]
        rms_energy = float(rms_vals.mean())
        dynamic_range = float(np.ptp(rms_vals))
        crescendo    = float(np.max(np.diff(rms_vals)))
        silence_ratio = float(np.sum(y == 0) / len(y))

        # 4. Pitch & harmony
        chroma_stft = float(librosa.feature.chroma_stft(y=y, sr=sr).mean())
        chroma_cqt  = float(librosa.feature.chroma_cqt(y=y, sr=sr).mean())
        hnr         = float(librosa.effects.harmonic(y).mean())
        pitch_variation = float(np.std(librosa.yin(y, sr=sr, fmin=30, fmax=2000)))

        # 5. Spectral
        spec_centroid  = float(librosa.feature.spectral_centroid(y=y, sr=sr).mean())
        spec_bandwidth = float(librosa.feature.spectral_bandwidth(y=y, sr=sr).mean())
        spec_contrast  = float(librosa.feature.spectral_contrast(y=y, sr=sr).mean())

        # 6. MFCCs (1–12)
        mfccs       = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=12)
        mfcc_means  = [float(m.mean()) for m in mfccs]

        # 7. Assemble dict
        features = {
            "Tempo":               tempo,
            "Beat Strength":       beat_strength,
            "Transient Strength":  transient_strength,
            "Note Density":        note_density,
            "Zero Crossing Rate":  zcr,
            "RMS Energy":          rms_energy,
            "Dynamic Range":       dynamic_range,
            "Crescendo Detection": crescendo,
            "Silence Ratio":       silence_ratio,
            "Chroma STFT":         chroma_stft,
            "Chroma CQT":          chroma_cqt,
            "Harmonic-to-Noise Ratio": hnr,
            "Pitch Variation":     pitch_variation,
            "Spectral Centroid":   spec_centroid,
            "Spectral Bandwidth":  spec_bandwidth,
            "Spectral Contrast":   spec_contrast,
        }
        for idx, val in enumerate(mfcc_means, start=1):
            features[f"MFCC_{idx}"] = val

        return features

    except Exception as e:
        logger.error(f"Error extracting features from {file_path}: {e}")
        return None



# Process chunks → per-chunk CSV
def process_chunks():
    feats = []
    for fname in sorted(os.listdir(CHUNK_FOLDER)):
        path = os.path.join(CHUNK_FOLDER, fname)
        out = extract_features(path)
        if out: feats.append(out)
    if not feats:
        raise ValueError("No chunks extracted")
    pd.DataFrame(feats).to_csv(os.path.join(FEATURE_FOLDER,'features_24.csv'), index=False)
    logger.info("Saved raw features CSV")

# Predict using loaded model & scaler
def predict_score(arr):
    if model is None: raise ValueError("Model missing")
    if scaler is None: raise ValueError("Scaler missing")
    # arr shape (24, F)
    scaled = scaler.transform(arr)
    avg_features = np.mean(scaled, axis=0)
    seq = avg_features.reshape(1, -1)
    p = model.predict(seq)[0][0]
    return float(np.clip(p, 20.0, 30.0))

# Cleanup
def cleanup_folders():
    for fd in [UPLOAD_FOLDER, CHUNK_FOLDER, FEATURE_FOLDER]:
        for f in os.listdir(fd):
            path = os.path.join(fd,f)
            if os.path.isdir(path): shutil.rmtree(path)
            else: os.remove(path)
    logger.info("Cleaned folders")

# I yoinked this UI stuff from another project of mine

import tkinter as tk
from tkinter import ttk, messagebox
from queue import Queue
from threading import Thread

class DCIJudgeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("DCIJudge.com Local Edition (2025)")
        self.root.geometry("600x400")
        self.root.resizable(False, False)
        self.queue = Queue()
        
        # Title
        tk.Label(root, text="DCIJudge.com but local", font=("Arial", 20, "bold")).pack(pady=15)
        
        # URL input
        tk.Label(root, text="YouTube Link:", font=("Arial", 11)).pack(anchor="w", padx=20)
        self.url_entry = tk.Entry(root, width=60, font=("Arial", 10))
        self.url_entry.pack(padx=20, pady=5)
        
        # Submit button
        self.submit_btn = tk.Button(root, text="Predict Score", 
                                     command=self.on_submit,
                                     font=("Arial", 12, "bold"),
                                     bg="#2b7fff", fg="white",
                                     padx=20, pady=10)
        self.submit_btn.pack(pady=15)
        
        # Progress bar
        self.progress = ttk.Progressbar(root, length=500, mode='determinate')
        self.progress.pack(padx=20, pady=10)
        
        # Status label
        self.status_label = tk.Label(root, text="", font=("Arial", 10), fg="#666")
        self.status_label.pack(pady=5)
        
        # Result label
        self.result_label = tk.Label(root, text="", font=("Arial", 18, "bold"), fg="#4CAF50")
        self.result_label.pack(pady=20)
        
        self.check_queue()
    
    def on_submit(self):
        url = self.url_entry.get().strip()
        if not url:
            messagebox.showerror("Error", "Please enter a YouTube link")
            return
        
        self.submit_btn.config(state="disabled")
        self.url_entry.config(state="disabled")
        self.result_label.config(text="")
        self.progress['value'] = 0
        
        # Start worker thread
        thread = Thread(target=self.worker, args=(url,), daemon=True)
        thread.start()
    
    # worker thread function
    def worker(self, url):
        try:
            score = run_pipeline(url, self.update_progress)
            if score is not None:
                self.queue.put(("success", score))
            else:
                self.queue.put(("error", "Pipeline returned None"))
        except Exception as e:
            self.queue.put(("error", str(e)))

    # progress update callback
    def update_progress(self, stage, progress):
        self.queue.put(("progress", stage, progress))
    
    # check queue for updates
    def check_queue(self):
        try:
            while True:
                msg = self.queue.get_nowait()
                if msg[0] == "progress":
                    stage = msg[1]
                    progress = msg[2]
                    self.progress['value'] = progress
                    self.status_label.config(text=stage, fg="#333")
                elif msg[0] == "success":
                    score = msg[1]
                    self.result_label.config(text=f"Score: {score}/30", fg="#4CAF50")
                    self.status_label.config(text="Done!")
                    self.submit_btn.config(state="normal")
                    self.url_entry.config(state="normal")
                elif msg[0] == "error":
                    messagebox.showerror("Error", msg[1])
                    self.status_label.config(text="Error occurred", fg="#F44336")
                    self.submit_btn.config(state="normal")
                    self.url_entry.config(state="normal")
        except:
            pass
        
        self.root.after(100, self.check_queue)


if __name__=='__main__':
    root = tk.Tk()
    app = DCIJudgeApp(root)
    root.mainloop()
