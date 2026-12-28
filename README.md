# ECG "The Works" Analyzer

Created by **lencaleena**.

Precision vector PDF ECG + 2025 AHA/ACC Blood Pressure report engine. Reads raw vector waveforms directly from PDF graphics streams (ignoring printed BPM and header text), verifies calibration pulses, computes exact R-R intervals, full HRV metrics, signal-averaged morphology, **28 lead-aware rhythm/arrhythmia checks**, and generates a 4-page Kardia-style PDF report.

## Files in This Repository
- `ecg_works_analyzerV3.py` — Main analyzer & local/web server (v3)
- `requirements.txt` — Python dependencies
- `Procfile` — Render/Heroku web process start command
- `README.md` — Setup and deployment instructions

## Run Locally on Windows (Command Prompt / PowerShell)
```bat
pip install -r requirements.txt
python ecg_works_analyzerV3.py --web --port 8765
```
Open `http://127.0.0.1:8765` in your browser.

CLI one-shot:
```bat
python ecg_works_analyzerV3.py input.pdf --bp 118/76 --sex male --out report.pdf
```

## Run Locally in Termux / Linux / macOS
```bash
pip install -r requirements.txt
python3 ecg_works_analyzerV3.py --web --port 8765
```

## Deploy on Render (from GitHub)
1. Upload `ecg_works_analyzerV3.py`, `requirements.txt`, `Procfile`, and `README.md` to your GitHub repository root on branch `main`.
2. In Render, click **New +** -> **Web Service** and connect that repository.
3. Settings:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python3 ecg_works_analyzerV3.py --web --port $PORT`
   - **Health Check Path:** `/healthz`
4. Click **Create Web Service** and verify `<your-render-url>/healthz` returns `ok`.
