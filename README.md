# AI-Powered Real-Time Driver Drowsiness Detection & Monitoring System

A modular, real-time computer vision and fatigue-monitoring application built with **Python 3.13**, **OpenCV**, **MediaPipe Face Landmarker**, **NumPy**, **SQLite**, **Pygame**, **Plotly**, and **Streamlit**.

> **Disclaimer:** Risk score categories (`NORMAL 0–24`, `WARNING 25–49`, `DROWSY 50–74`, `CRITICAL 75–100`) are configurable software heuristics intended for academic/portfolio demonstration and are not clinically or automotive-safety certified thresholds.

---

## Table of Contents

- [Key Features](#key-features)
- [Technology Stack (Frontend, Backend & AI)](#technology-stack-frontend-backend--ai)
- [Is Machine Learning or Deep Learning Used?](#is-machine-learning-or-deep-learning-used)
- [Core Logic & Pipeline](#core-logic--pipeline)
- [Project Structure](#project-structure)
- [Installation (Windows 10/11 PowerShell)](#installation-windows-1011-powershell)
- [Running the Application](#running-the-application)
- [Running Tests](#running-tests)
- [Privacy & Future Expansion](#privacy--future-expansion)

---

## Key Features

- **Dual Video Input Modes:** Live webcam capture (`CAP_DSHOW` on Windows with fallback) and uploaded or local recorded video playback (`.mp4`, `.avi`, `.mov`, `.mkv`).
- **Persistent Background Pipeline:** Runs computer vision in a dedicated worker thread (`src/session_manager.py`) so Streamlit UI reruns never reopen or block the camera.
- **478-Point Facial Landmark Detection:** Real-time eye, lip, and facial keypoint localization with low-light cabin warnings.
- **Driver Fatigue Metrics:**
  - Left, right, and average **Eye Aspect Ratio (EAR)**
  - Timestamp-based rolling **PERCLOS (%)** and blink frequency (`blinks/min`)
  - Inner-lip **Mouth Aspect Ratio (MAR)** for sustained yawning detection (ignoring brief speech)
  - **3D Head Pose** estimation (`Pitch`, `Yaw`, `Roll` via `cv2.solvePnP`) for sustained head nodding
- **Supervised Driver Calibration:** 5-second forward-facing baseline collection computes a personalized eye-closure threshold and saves multi-driver profiles to SQLite.
- **Rule-Based Drowsiness Risk Engine (`0–100`):** Non-double-counting weighted fusion with EMA smoothing, hysteresis anti-flicker state transitions, recovery decay, and separate `NO_FACE` handling.
- **Audio & Visual Alerts:** Cooldown-protected `pygame.mixer` audible warnings, HUD video overlays, mute/volume controls, and sound testing.
- **6-Page Monitoring Dashboard:** `Overview`, `Live Monitoring`, `Analytics` (interactive Plotly charts), `Event Log` (type & date filtering), `Settings`, and `Session Report` (with CSV export).

---

## Technology Stack (Frontend, Backend & AI)

### Frontend (UI & Visualization)
| Technology | Role |
| :--- | :--- |
| **Streamlit (`>=1.68.0`)** | 6-page interactive web dashboard (`app.py`) with `@st.fragment` non-blocking live refreshes and `@st.cache_resource` persistent session state |
| **Custom CSS & `.streamlit/config.toml`** | Matte black sidebar, Dark/Light mode theme switcher, status badges, progress indicators, and clean telemetry cards |
| **Plotly (`>=7.2.0`)** | Interactive fatigue risk gauge and live time-series charts (`Risk Score`, `PERCLOS`, `EAR`, `Blink Rate`, and session comparisons) |
| **Pandas (`>=3.1.0`)** | Tabular formatting for analytics charts and the SQLite Event Log |

### Backend (Processing, Persistence & Alerts)
| Technology | Role |
| :--- | :--- |
| **Python 3.13** | Core application language and multi-threaded background monitoring (`threading`) |
| **OpenCV (`>=5.1.0`)** | Webcam/video capture, BGR/RGB conversion, HUD overlay drawing, and `cv2.solvePnP` 3D head-pose estimation |
| **NumPy (`>=2.5.0`) & SciPy (`>=1.18.0`)** | Vector norms, Euclidean distances, and percentile/median baseline statistics |
| **SQLite (`sqlite3`)** | Lightweight relational database (`database/drowsiness.db`) with parameterized queries and CSV export |
| **Pygame (`pygame.mixer >=2.6.1`)** | Non-blocking audio playback for drowsiness warning chimes (`assets/alert.wav`) |
| **Pytest (`>=9.2.0`)** | Automated unit and integration test suite (`tests/`) |

### AI / Computer Vision Model
| Technology | Role |
| :--- | :--- |
| **MediaPipe Face Landmarker (`>=1.3.0`)** | Pre-trained deep learning model (`models/face_landmarker.task`) predicting 478 facial landmarks in real time on CPU |

---

## Is Machine Learning or Deep Learning Used?

**Yes — a hybrid approach combining Pre-Trained Deep Learning with Explainable Computer Vision Geometry:**

1. **Deep Learning (Pre-Trained Perception):**
   - **MediaPipe Face Landmarker** (`models/face_landmarker.task`, running on LiteRT/TFLite with XNNPACK CPU acceleration) uses deep neural networks to detect the driver's face and localize **478 3D facial landmarks** per frame.
2. **Deterministic Math & Rule-Based Logic (Explainable Decision Engine):**
   - Rather than training a black-box classifier from scratch, fatigue indicators (**EAR**, **MAR**, **PERCLOS**, **3D Head Pose**) and the **`0–100` Risk Engine** use geometric ratios, timestamped rolling windows, exponential smoothing, and hysteresis rules. This makes thresholds transparent, calibratable per driver, and fast on standard laptop CPUs.
3. **Ready for Future Deep Learning Expansion (Hooks Only):**
   - `SequenceFeatureBuffer` (`src/drowsiness.py`) prepares rolling `(T, 8)` time-series feature vectors for a future **LSTM** fatigue classifier.
   - `DistractionDetectorHook` (`src/session_manager.py`) provides a clean interface for an optional future **YOLO** phone/seatbelt detector. *(Neither LSTM nor YOLO is currently bundled or required to run the app.)*

---

## Core Logic & Pipeline

```text
Webcam / Video Frame (src/camera.py)
        │
        ▼
MediaPipe Face Landmarker + Brightness Check (src/face_detection.py)
        │  (478 landmarks in px/normalized coords)
        ▼
Geometric Feature Extraction (src/features.py)
  ├─ EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
  ├─ MAR = (v1 + v2 + v3) / (3 * mouth_width)
  └─ Head Pose (Pitch, Yaw, Roll via cv2.solvePnP)
        │
        ▼
Driver Calibration (src/calibration.py) & Temporal Trackers (src/drowsiness.py)
  ├─ Personalized eye threshold = baseline_ear * sensitivity_ratio
  ├─ Blink count & rate (closed duration 0.06s–0.45s)
  ├─ Rolling PERCLOS (% of window with eyes closed, timestamp-based)
  ├─ Sustained yawn detection (high MAR >= min duration + cooldown)
  └─ Sustained head-nod detection (downward pitch >= min duration)
        │
        ▼
Rule-Based Risk Engine (0–100)
  ├─ Avoids double-counting correlated eye-closure & PERCLOS signals
  ├─ Asymmetric EMA smoothing + hysteresis to prevent state flickering
  └─ States: NO_FACE | NORMAL (0–24) | WARNING (25–49) | DROWSY (50–74) | CRITICAL (75–100)
        │
        ├──► Audio & Visual Alerts (src/alerts.py)  [cooldown-gated Pygame + HUD]
        └──► SQLite Logging (src/database.py)       [metadata-only sessions & events]
```

---

## Project Structure

```text
Driver-Drowsiness-Detection/
├── .streamlit/
│   └── config.toml            # Default Streamlit dark theme & browser settings
├── app.py                     # 6-page Streamlit monitoring dashboard
├── config.py                  # Central paths and configurable thresholds
├── pytest.ini                 # Pytest configuration
├── requirements.txt           # Python 3.13-compatible dependencies
├── README.md
├── src/
│   ├── camera.py              # Thread-safe webcam & video file capture + camera probe
│   ├── face_detection.py      # MediaPipe Face Landmarker wrapper & landmark drawing
│   ├── features.py            # EAR, MAR, and solvePnP 3D head pose estimation
│   ├── drowsiness.py          # Blink, PERCLOS, yawn, head-nod trackers & Risk Engine
│   ├── calibration.py         # Supervised driver-specific baseline EAR calibration
│   ├── alerts.py              # Pygame audio alerts, cooldown logic & visual overlays
│   ├── database.py            # Parameterized SQLite persistence & CSV export
│   └── session_manager.py     # Persistent background worker & expansion hooks
├── models/
│   └── face_landmarker.task   # Official MediaPipe Face Landmarker model
├── data/
│   └── sample_videos/         # Optional local test videos (.mp4, .avi, .mov)
├── assets/
│   ├── alert.wav              # Dual-tone warning sound
│   └── logo.png               # Application emblem
├── database/
│   └── drowsiness.db          # SQLite database (auto-initialized at runtime)
└── tests/
    ├── test_alerts.py
    ├── test_camera.py
    ├── test_database.py
    ├── test_drowsiness.py
    ├── test_ear.py
    ├── test_face_detection.py
    └── test_mar.py
```

---

## Installation (Windows 10/11 PowerShell)

1. **Clone or open the repository directory:**
   ```powershell
   cd "E:\C GDG\Driver Drowsiness\Driver-Drowsiness-Detection"
   ```

2. **Create and activate a Python 3.13 virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If script execution is restricted, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)*

3. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Download the official MediaPipe Face Landmarker model** (if `models\face_landmarker.task` is not already present):
   ```powershell
   Invoke-WebRequest `
     -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" `
     -OutFile "models\face_landmarker.task"
   ```

---

## Running the Application

1. **Launch the Streamlit Dashboard:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   streamlit run app.py
   ```
   Open the local URL shown in the terminal (default `http://localhost:8501`).

2. **Test Webcam Capture Standalone:**
   ```powershell
   python -m src.camera --show
   ```
   *(Press `Q` in the preview window to quit.)*

---

## Running Tests

Run the full automated unit and integration test suite:
```powershell
python -m pytest -v
```

---

## Privacy & Future Expansion

- **Privacy-by-Default:** SQLite stores only numeric telemetry metadata (`sessions`, `drowsiness_events`, `calibration_profiles`) — raw webcam images and video frames are never saved to the database.
- **Recommended `.gitignore` entries before pushing to GitHub:** `.venv/`, `__pycache__/`, `.pytest_cache/`, `database/*.db`, and temporary/large sample videos in `data/sample_videos/`.
