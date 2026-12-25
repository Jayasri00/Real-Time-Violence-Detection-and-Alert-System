# Real-Time Violence Detection & Alert System

A modular deep learning application that detects violent activity in **uploaded videos** and **multiple live webcam / CCTV streams** using a **fine-tuned Hugging Face VideoMAE** model, with **real-time statistics**, **cooldown-protected Twilio SMS alerts**, and **SQLite + Pandas + Plotly analytics**.

---

## Key Features

1. **Clip-Based Violence Classification (VideoMAE + PyTorch)**  
   Analyzes **16 chronologically ordered forward frames** (224×224, ImageNet-normalized) to capture *motion over time* — not single still images.
2. **Video Upload & Timeline Inspection**  
   Scores uploaded videos (`mp4`, `avi`, `mov`, `mkv`) using sliding windows, plots raw vs. smoothed confidence scores with Plotly, groups flagged timestamps into incident segments, shows alert frame snapshots, and exports results CSV or an annotated MP4.
3. **Multi-Camera Live Monitoring**  
   Supports USB webcams, RTSP/IP CCTV streams, or looping sample video files simultaneously using **per-camera reader threads**, bounded frame buffers, and **one shared VideoMAE model** served by a round-robin inference worker thread.
4. **False-Alarm & Credit Protection**  
   Combines rolling score smoothing, **consecutive-clip confirmation**, per-camera **SMS cooldown timers**, non-blocking background Twilio sending, and a **Dry-Run Mode** enabled by default.
5. **Persistent History & Analytics (SQLite + Pandas + Plotly)**  
   Logs confirmed alerts, warning-level clips, SMS status, latency, and snapshot thumbnails to SQLite, with interactive filters, 4 Plotly dashboards, and CSV export.

---

## Model Performance (Existing Fine-Tuned RWF-2000 Model)

Base model: `Nikeytas/videomae-crime-detector-ultra-v1` (fine-tuned in Google Colab on **RWF-2000** for 8 epochs; best checkpoint saved from **Epoch 1** / step 102 to avoid overfitting).

Evaluated on **400 held-out test videos** (200 violence, 200 non-violence):

| Metric | Value | Meaning |
|---|---|---|
| **Accuracy** | **76.0%** | 304 / 400 videos classified correctly (121 TN, 183 TP) |
| **Violence Recall** | **91.5%** | Catches **183 / 200** fights (only 17 missed) |
| **Violence Precision** | **69.8%** | 79 false alarms — mitigated using smoothing & K-clip confirmation |
| **Violence F1 Score** | **79.2%** | Balanced recall/precision score |

The confusion matrix and validation curve plot are stored in `data/models/videomae/evaluation_results.png` and viewable inside **History & Analytics → Fine-Tuned Model Performance**.

---

## Folder Structure

```text
violence_detection_system/
├── app.py                      # Streamlit entry point & @st.cache_resource setup
├── config/
│   └── settings.py             # Central thresholds, paths, and .env loading
├── core/
│   ├── model_loader.py         # Thread-safe single VideoMAE loader (GPU/CPU + Demo fallback)
│   ├── predictor.py            # Forward 16-frame sampling, normalization & inference
│   ├── video_processor.py      # Uploaded video sliding-window scan & segment grouping
│   ├── stream_manager.py       # Multi-camera reader threads + shared inference worker
│   └── stats_tracker.py        # Thread-safe live FPS, latency & alert counters
├── services/
│   ├── alert_service.py        # Twilio SMS with cooldown, async send & dry-run mode
│   └── history_logger.py       # SQLite event logger, snapshots & Pandas queries
├── ui/
│   ├── components.py           # Overlays, placeholders & mini Plotly sparklines
│   ├── page_live_monitor.py    # Multi-camera grid with @st.fragment auto-refresh
│   ├── page_upload.py          # Upload inspector, Plotly timeline & downloads
│   ├── page_analytics.py       # Pandas/Plotly dashboards & alert snapshot gallery
│   └── page_settings.py        # Camera CRUD, thresholds, Twilio test & model info
├── training/
│   └── README_TRAINING.md      # Notes on the RWF-2000 Colab training run
├── data/
│   ├── models/videomae/        # Final inference weights (config, safetensors, eval plot)
│   ├── uploads/                # Temporary uploads & annotated videos
│   ├── snapshots/              # Saved JPEG thumbnails for confirmed alerts
│   └── history/                # detections.db SQLite database
├── tests/
│   └── test_pipeline.py        # Automated tests (no GPU or Twilio charges needed)
├── .env.example                # Twilio credentials template
├── .gitignore                  # Protects .env, large model weights & runtime data
└── requirements.txt            # Python dependencies
```

---

## How to Run (Windows)

### 1. Run with the Python environment containing all packages
If you have multiple Python versions installed, use the **AMD64 Python 3.13** executable where PyTorch, OpenCV, and Streamlit are installed (or activate your own venv and run `pip install -r requirements.txt`):

```powershell
cd C:\Users\JayaSri\.gemini\antigravity\scratch\violence_detection_system
C:\Users\JayaSri\AppData\Local\Programs\Python\Python313\python.exe -m streamlit run app.py
```

### 2. Optional: Enable Real Twilio SMS Alerts
1. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Fill in `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_PHONE_NUMBER`, and `ALERT_TO_NUMBERS` (use E.164 format like `+91XXXXXXXXXX`).
3. Keep `SMS_DRY_RUN=true` while testing. Once ready, uncheck **Dry-Run Mode** in **Settings → Twilio SMS Alerts** and click **Send Test SMS**.

### 3. Tip for Testing Multiple CCTV Feeds on One Laptop
In **Settings → Camera Sources**, add:
- Your built-in webcam (`source_type = webcam`, `source = 0`), **and**
- One or more sample `.mp4` videos (`source_type = video_file`, full path to the video). They loop automatically to simulate live RTSP CCTV cameras!

### 4. Run Automated Tests
```powershell
C:\Users\JayaSri\AppData\Local\Programs\Python\Python313\python.exe -m pytest tests/test_pipeline.py -v
```
*(Or without pytest: `python -c "import tests.test_pipeline as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]; print('All passed')"`.)*

---

## Key Improvements Made Over the Original Prototype

- **Fixed silent model-path bug:** Directly loads `data/models/videomae/` instead of silently falling back to Hugging Face Hub.
- **Fixed backwards frame padding:** Replaced reversed 8→16 frame mirroring with strictly chronological forward 16-frame sampling.
- **Eliminated repeated 329 MB reloads:** Uses `@st.cache_resource` so the model loads **once** per server run instead of on every button click.
- **Replaced placeholder camera UI with real multi-stream engine:** Threaded reader loops, bounded deques, auto-reconnect, and a single shared inference worker.
- **Upgraded SMS alerting:** Replaced "once per session" with per-camera cooldowns, async background sending, Dry-Run safety, and UI controls.
- **Removed ~1.6 GB of unused training checkpoints** from deployment storage.
- **Added SQLite + Pandas + Plotly analytics** and cleaned up `.gitignore`, `requirements.txt`, and hardcoded phone numbers.
